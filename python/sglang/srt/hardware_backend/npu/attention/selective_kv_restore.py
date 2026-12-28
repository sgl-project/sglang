"""Request-owned KV loaded in two phases for Ascend DSA prefill."""

from __future__ import annotations

import logging
from typing import Callable

import torch

logger = logging.getLogger(__name__)


def _make_device_event(device: torch.device):
    if device.type != "cpu":
        return torch.get_device_module(device).Event()
    return None


def anchor_groups(layer_count: int, skips_topk: Callable[[int], bool]):
    """Map each fresh-top-k layer to its consumers, including itself.

    Models that compute top-k independently in every layer yield singleton groups.
    """
    anchors = [layer for layer in range(layer_count) if not skips_topk(layer)]
    if not anchors or anchors[0] != 0:
        raise ValueError(
            "Selective KV restore requires the first layer to compute top-k"
        )
    ends = anchors[1:] + [layer_count]
    return {start: range(start, end) for start, end in zip(anchors, ends)}


def _build_host_selection_mask(
    topk: torch.Tensor, start: int, length: int
) -> torch.Tensor:
    """Build a static-shape boolean mask over [0, length) on topk.device.

    Out-of-range indices (padding -1, device-resident L1 prefix < start, and
    newly extended suffix >= start + length) are routed to a trailing sink slot
    at ``length`` so NPU execution avoids dynamic-shape masked_select/nonzero.
    """
    if length <= 0:
        return torch.zeros(0, dtype=torch.bool, device=topk.device)
    if topk.numel() == 0:
        return torch.zeros(length, dtype=torch.bool, device=topk.device)
    raw = topk.reshape(-1).to(torch.int64) - start
    in_range = (raw >= 0) & (raw < length)
    sink = torch.full_like(raw, length)
    safe = torch.where(in_range, raw, sink)
    selected = torch.zeros(length + 1, dtype=torch.bool, device=topk.device)
    selected[safe] = True
    return selected[:length]


class SelectiveKVRestore:
    def __init__(
        self,
        controller,
        groups,
        prefix_start,
        host_rows,
        device_slots,
        release_host,
        *,
        metrics=None,
    ):
        self.controller = controller
        self.groups = groups
        self.prefix_start = prefix_start
        self.host_rows = host_rows
        self.device_slots = device_slots
        self.device_slots_cpu = device_slots.cpu()
        self._release_host = release_host
        self._metrics = metrics
        self._bytes_copied = 0
        self._timings = []
        self._last_row_copy = None
        self._group = None
        self._group_bytes_per_layer = 0
        self._main_ready = None
        self._loaded_offsets: dict[int, torch.Tensor] = {}
        self.materialized = False
        self._index_ready = self._submit_component("index")

    @classmethod
    def try_start(cls, cache, req, host_rows, hit_length, release_host):
        if (
            req.kv.holds_kv
            or req.skip_radix_cache_insert
            or req.session is not None
            or len(host_rows) != hit_length
            or host_rows.device.type != "cpu"
            or req.prefix_len % cache.page_size
            or hit_length % cache.page_size
        ):
            return None
        allocator = cache.token_to_kv_pool_allocator
        slots = allocator.alloc(hit_length)
        if slots is None:
            return None
        try:
            return cls(
                cache.cache_controller,
                cache.selective_restore_groups,
                req.prefix_len,
                host_rows,
                slots,
                release_host,
                metrics=cache.metrics_collector,
            )
        except BaseException:
            allocator.free(slots)
            raise

    def _submit_component(self, component):
        from sglang.srt.mem_cache.l2_transfer import L2Transfer
        from sglang.srt.mem_cache.pool_host.mla import MLAComponentSource

        entry = self.controller.mem_pool_host.anchor_entry
        pool = entry.host_pool
        if self._metrics is not None:
            buffers = (
                (pool.index_k_buffer, pool.index_k_scale_buffer)
                if component == "index"
                else (pool.k_buffer,)
            )
            page_bytes = sum(buf[0].nbytes for buf in buffers if buf is not None)
        # The supported SDMA layout uses physical CPU indices for both ends.
        transfer = L2Transfer(
            MLAComponentSource(pool, component),
            entry.device_pool,
            self.host_rows,
            self.device_slots_cpu,
        )
        completion = self.controller.l2_transfer_engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=1
        )
        if self._metrics is not None:
            self._bytes_copied += len(self.host_rows) // pool.page_size * page_bytes
            if completion.timing_enabled:
                self._timings.append((completion.start_event, completion.finish_event))
        return completion.finish_event

    def wait_for_index(self):
        self._index_ready.wait()

    def _selected_rows(self, offsets):
        return (
            self.host_rows.index_select(0, offsets),
            self.device_slots_cpu.index_select(0, offsets),
        )

    def _plan_group(self, layer_id: int, mask_cpu: torch.Tensor):
        if self._group is not None:
            self._wait_for_group()
        if layer_id not in self.groups:
            raise RuntimeError(f"Unexpected top-k group at layer {layer_id}")
        loaded = self._loaded_offsets.get(layer_id)
        need_mask = mask_cpu if loaded is None else (mask_cpu & ~loaded)
        offsets = need_mask.nonzero(as_tuple=True)[0]
        if not offsets.numel():
            return None
        if loaded is None:
            self._loaded_offsets[layer_id] = mask_cpu.clone()
        else:
            loaded |= mask_cpu
        return self._selected_rows(offsets)

    def _retire_group(self):
        group = self._group
        self._bytes_copied += self._group_bytes_per_layer * group.completed_layers
        if group.timing and group.completed_layers == len(group.layers):
            self._timings.append(group.timing)
        self._group = None

    def _wait_for_group(self):
        # All layers use the same transfer stream, so the tail covers the group.
        self._last_row_copy = self._group.wait(self._group.layers[-1])
        self._retire_group()

    def wait_for_layer(self, layer_id: int):
        """Wait for this layer's event to be recorded, then fence attention."""
        if self._group is None:
            return
        try:
            if layer_id == self._group.layers[-1]:
                self._wait_for_group()
            else:
                self._group.wait(layer_id)
        except RuntimeError:
            logger.exception("Sparse KV row copy failed; restoring the full main KV")
            self.restore_full_main()

    def _copy_main_rows(self, layers: range, rows):
        host_pool = self.controller.mem_pool_host.anchor_entry.host_pool
        if self._metrics is not None:
            from sglang.srt.mem_cache.l2_transfer import make_timing_event_pair

            start, self._last_row_copy, timed = make_timing_event_pair()
            if timed:
                start.record()
                self._timings.append((start, self._last_row_copy))
        else:
            self._last_row_copy = _make_device_event(self.device_slots.device)
        try:
            self._bytes_copied += host_pool.load_main_rows_for_layers(*rows, layers)
        finally:
            # A later group or fallback can safely reuse the rows after all
            # successfully enqueued copies, including a partially failed group.
            if self._last_row_copy is not None:
                self._last_row_copy.record()

    def _wait_for_copies(self):
        self._index_ready.synchronize()
        if self._group is not None:
            self._group.synchronize()
            self._retire_group()
        elif self._last_row_copy is not None:
            self._last_row_copy.synchronize()

    def enqueue_materialize(self):
        """Order missing rows on the current stream. Reusing staging slots can block."""
        if self.materialized or self._main_ready is not None:
            return
        self._index_ready.wait()
        try:
            # Prefill may have stopped before consuming all shared layers.
            if self._group is not None:
                self._wait_for_group()
            elif self._last_row_copy is not None:
                self._last_row_copy.wait()
            for layer_id, layers in self.groups.items():
                loaded = self._loaded_offsets.get(layer_id)
                if loaded is None:
                    self._copy_main_rows(
                        layers, (self.host_rows, self.device_slots_cpu)
                    )
                else:
                    missing = (~loaded).nonzero(as_tuple=True)[0]
                    if missing.numel():
                        self._copy_main_rows(layers, self._selected_rows(missing))
            self._main_ready = self._last_row_copy or self._index_ready
        except RuntimeError:
            logger.exception("Sparse KV completion failed; restoring the full main KV")
            self._wait_for_copies()
            self._main_ready = self._submit_component("main")

    def finish_materialize(self):
        """Synchronize pending decode-completion copies and drop the host lock."""
        if self.materialized:
            return
        self.release()
        self.materialized = True

    def materialize(self):
        """Fill the missing main KV rows for each group before ordinary decode."""
        self.enqueue_materialize()
        self.finish_materialize()

    def restore_full_main(self):
        """Restore the complete main KV using the bulk transfer path."""
        if self.materialized:
            return
        if self._main_ready is None:
            self._wait_for_copies()
            self._main_ready = self._submit_component("main")
        self.finish_materialize()

    def release(self):
        """Drain transfers and drop the host lock before private slots can be freed."""
        if self._release_host is None:
            return
        if self._main_ready is not None:
            self._main_ready.synchronize()
        else:
            self._wait_for_copies()
        self._release_host()
        self._release_host = None
        if self._metrics is not None:
            from sglang.srt.mem_cache.hicache_storage import PoolName

            self._metrics.increment_load_back_num_tokens(
                num_tokens=len(self.host_rows), pool=PoolName.KV.value
            )
            self._metrics.increment_load_back_num_bytes(self._bytes_copied)
            # Exclude model execution between separate groups of copies.
            if self._timings:
                duration_ms = sum(
                    start.elapsed_time(end) for start, end in self._timings
                )
                self._metrics.observe_load_back_duration(duration_ms / 1000)


def restore_selected_main_kv(layer_id, topk, forward_batch):
    states = forward_batch.selective_kv_restores
    if states is None:
        return
    if getattr(forward_batch, "npu_indexer_topk_is_local", False):
        # The indexer and attention use the same cached TP plan. query_lens
        # includes zeros for requests outside this rank and excludes padding.
        plan = getattr(forward_batch, "npu_dsa_token_shard_plan", None)
        lengths = plan.query_lens if plan is not None else None
    else:
        lengths = forward_batch.extend_seq_lens_cpu
    query_count = sum(lengths) if lengths is not None else 0
    if (
        lengths is None
        or len(states) != len(lengths)
        or topk is None
        or topk.ndim < 2
        or topk.shape[0] < query_count
    ):
        for state in states:
            if state is not None:
                state.restore_full_main()
        return

    # Build per-request selection masks on device first and coalesce into a
    # single D2H transfer so later requests do not stall behind earlier H2D DMAs.
    pending = []
    masks = []
    start = 0
    for state, length in zip(states, lengths):
        end = start + length
        if length and state is not None and not state.materialized:
            masks.append(
                _build_host_selection_mask(
                    topk[start:end], state.prefix_start, len(state.host_rows)
                )
            )
            pending.append(state)
        start = end

    if not pending:
        return

    combined = masks[0] if len(masks) == 1 else torch.cat(masks)
    cpu_masks = combined.cpu().split([len(state.host_rows) for state in pending])

    # Batch requests by layer so their first layers can all run as soon as
    # the first event is ready, even for long index-sharing groups.
    try:
        plans = []
        for state, mask in zip(pending, cpu_masks):
            rows = state._plan_group(layer_id, mask)
            if rows is not None:
                plans.append((state, *rows))
        if not plans:
            return
        first, host, slots = plans[0]
        if len(plans) > 1:
            host = torch.cat([rows for _, rows, _ in plans])
            slots = torch.cat([dest for _, _, dest in plans])
        pool = first.controller.mem_pool_host.anchor_entry.host_pool
        stream = first.controller.l2_transfer_engine.host_to_device_stream
        group = pool.submit_main_group(
            host,
            slots,
            first.groups[layer_id],
            stream,
            timing=first._metrics is not None,
        )
        for state, rows, _ in plans:
            state._group = group
            state._group_bytes_per_layer = len(rows) * group.row_bytes
    except RuntimeError:
        logger.exception(
            "Sparse KV group submission failed; restoring the full main KV"
        )
        for state in pending:
            state.restore_full_main()


def configure_selective_restore(cache):
    """Check serving constraints, then let the MLA pool validate its storage."""
    from sglang.srt import runtime_context as runtime
    from sglang.srt.configs.model_config import (
        dsa_layer_skips_topk,
        get_dsa_index_kpool,
        is_deepseek_dsa,
    )
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
    from sglang.srt.mem_cache.pool_host.npu_host_memory import host_memory_backend
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    memory = runtime.get_memory()
    parallel = runtime.get_parallel()
    config = runtime.process_model_config().hf_config
    controller = cache.cache_controller
    if (
        runtime.get_device().device != "npu"
        or not (is_npu_arch35() or is_npu_arch22())
        or not is_deepseek_dsa(config)
        or get_dsa_index_kpool(config) != 1
        or runtime.attention_backends()[0] != "ascend"
    ):
        raise ValueError(
            "Selective restore needs Ascend arch22/35 DSA with index_kpool=1"
        )
    # The H2D pipeline overlaps work within one prefill. Overlap scheduling
    # also allows a second batch to retire or reuse slots during that forward.
    if not runtime.get_schedule().disable_overlap_schedule:
        raise ValueError("Selective restore requires --disable-overlap-schedule")
    if (
        runtime.get_disagg().disaggregation_mode != "null"
        or runtime.get_spec().speculative_algorithm is not None
        or parallel.pp_size != 1
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_dcp_size != 1
    ):
        raise ValueError(
            "Selective restore supports TP without PD, PP, attention DP/CP/DCP "
            "or speculative decoding"
        )
    if (
        memory.enable_hisparse
        or memory.enable_unified_memory
        or memory.enable_session_radix_cache
        or memory.hicache_storage_backend is not None
        or envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.get()
        or cache.tree_components != (ComponentType.FULL,)
        or cache.host_memory_mode != "cache"
        or cache.linker is not None
        or cache.sidecar_pool_specs
    ):
        raise ValueError(
            "Selective restore needs resident FULL-only HiCache without sessions, "
            "unified memory, HiSparse, sparse offload or external storage"
        )
    if (
        controller is None
        or controller.io_backend != "kernel_ascend"
        or host_memory_backend() != "none"
    ):
        raise ValueError(
            "Selective restore needs kernel_ascend IO and "
            "SGLANG_HICACHE_HOST_MEM_BACKEND=none"
        )
    anchor = controller.mem_pool_host.anchor_entry
    pool = anchor.host_pool
    allocator = cache.token_to_kv_pool_allocator
    if (
        not isinstance(pool, MLATokenToKVPoolHost)
        or controller.is_kv_sharded
        or allocator.hands_out_virtual_ids
        or allocator.page_size != pool.page_size
        or anchor.packed_draft_device_pools
        or anchor.device_translate is not None
        or len(controller.mem_pool_host.entries) != 1
    ):
        raise ValueError(
            "Selective restore needs one physical MLA pool with matching page sizes"
        )
    groups = anchor_groups(
        pool.layer_num, lambda layer: dsa_layer_skips_topk(config, layer)
    )
    pool.enable_selective_restore(groups)
    return groups
