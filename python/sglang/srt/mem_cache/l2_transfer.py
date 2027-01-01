from __future__ import annotations

import logging
from contextlib import contextmanager
from functools import cache
from typing import Any, Callable, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.base import shared_host_layout_domains
from sglang.srt.utils import get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()


@cache
def _timing_events_supported() -> bool:
    try:
        device_module.Event(enable_timing=True)
        return True
    except (TypeError, NotImplementedError):
        logger.warning(
            "%s.Event does not support timing; L2 transfer timing is disabled",
            device_module.__name__,
        )
        return False


@cache
def _warn_direct_without_metadata_kernels() -> None:
    logger.warning(
        "HiCache io backend 'direct' moves KV with copy-engine DMA, which can queue "
        "ahead of the forward's small metadata host-to-device copies and stall the "
        "forward; set SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=1 to write that metadata "
        "with kernels instead."
    )


def make_timing_event_pair():
    timing_enabled = _timing_events_supported()
    kwargs = {"enable_timing": True} if timing_enabled else {}
    return device_module.Event(**kwargs), device_module.Event(**kwargs), timing_enabled


class L2Transfer(NamedTuple):
    host_pool: Any
    device_pool: Any
    host_indices: torch.Tensor
    device_indices: torch.Tensor
    layer_mapper: Optional[Callable[[int], Optional[int]]] = None
    is_draft: bool = False
    # Controller ids -> the rows the device pool indexes (a unified sub-pool's
    # id space); None when they index it as they are.
    device_translate: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    # A load copies every layer of this transfer before the first layer of the others:
    # for data a forward needs whole before it can start.
    before_layers: bool = False


class TransferCompletion(NamedTuple):
    start_event: Any
    finish_event: Any
    timing_enabled: bool


def host_dcp_size(transfer: L2Transfer) -> int:
    """The decode-context-parallel width of the transfer's host pool: a host
    pool that shards under DCP hands widened controller ids."""
    return getattr(transfer.host_pool, "dcp_size", 1)


def controller_virtual_ids(
    transfer: L2Transfer, indices: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """The device pool's local virtual ids that a transfer's controller ids
    name: what ``device_translate`` is applied to. Widened ids collapse by the
    host pool's DCP width. The copy and any tracking of the rows it touches
    read the ids through this one rule."""
    ids = transfer.device_indices if indices is None else indices
    dcp_size = host_dcp_size(transfer)
    return ids // dcp_size if dcp_size > 1 else ids


def l2_transfer_stream_block_quota(io_backend: str, *, is_load: bool = False) -> int:
    """CTA block quota one L2 transfer stream reserves for ``io_backend``.

    Derived from the HiCache transfer kernel block quota constants without
    triggering JIT builds so callers can reserve side-stream SMs before host
    pools are constructed. ``direct`` uses copy-engine DMA and reserves 0 SMs.
    """
    if io_backend != "kernel":
        return 0
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.kvcache.hicache import (
        DEFAULT_BLOCK_QUOTA,
        TMA_BLOCK_QUOTA,
        hicache_block_quota_from_env,
    )

    arch = current_arch()
    quota = TMA_BLOCK_QUOTA if arch.is_sm_at_least(9) else DEFAULT_BLOCK_QUOTA
    aot_override = envs.SGLANG_HICACHE_BLOCK_QUOTA.get()
    if aot_override is not None:
        quota = max(quota, aot_override)
    if is_load and arch.cuda is not None:
        load_override = hicache_block_quota_from_env(
            envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA
        )
        if load_override is not None:
            # Keep at least the stock quota because MLA and page_unified
            # host pools ignore SGLANG_HICACHE_LOAD_BLOCK_QUOTA.
            quota = max(quota, load_override)
    return quota


def l2_transfer_side_stream_sms(
    io_backend: str,
    *,
    enable_load: bool = True,
    enable_backup: bool = True,
) -> int:
    """Total side-stream SMs needed by an ``L2TransferEngine`` for active directions."""
    sms = 0
    if enable_load:
        sms += l2_transfer_stream_block_quota(io_backend, is_load=True)
    if enable_backup:
        sms += l2_transfer_stream_block_quota(io_backend, is_load=False)
    return sms


def register_l2_transfer_side_stream_sms() -> None:
    """Reserve side-stream SMs for configured L2 KV transfer engines.

    ``HiCacheController`` / ``L2TransferEngine`` are built after CUDA graph
    capture, so persistent kernels (e.g. MegaMoE) need these reservations
    registered before graph capture.
    """
    from sglang.srt.disaggregation.utils import decode_offloads_kvcache
    from sglang.srt.runtime_context import (
        get_disagg,
        get_memory,
        get_parallel,
        get_schedule,
        reserve_side_stream_sms,
    )

    try:
        memory = get_memory()
    except ValueError:
        # RuntimeContext may be unpublished in standalone unit tests.
        return
    io_backend = memory.hicache_io_backend
    try:
        disagg = get_disagg()
        has_decode_offload = decode_offloads_kvcache()
        has_host_pool_retraction = (
            disagg.disaggregation_decode_retraction_backup == "host_pool"
        )
        has_decode_radix_cache = (
            disagg.disaggregation_mode == "decode"
            and disagg.disaggregation_decode_enable_radix_cache
        )
    except ValueError:
        has_decode_offload = False
        has_host_pool_retraction = False
        has_decode_radix_cache = False
    try:
        runs_ahead = get_schedule().runs_ahead_of_forwards
    except ValueError:
        runs_ahead = True
    try:
        is_pp = get_parallel().pp_size > 1
    except ValueError:
        is_pp = False

    if memory.enable_hierarchical_cache:
        # Regular HiCache can overlap both H2D loads and D2H write-backs with
        # forward_stream. Host-pool retraction's fenced last-page D2H waits for
        # forward_stream and the next forward waits for it (or the host syncs),
        # so it never overlaps MegaMoE and needs no extra D2H quota.
        reserve_side_stream_sms(
            "l2_transfer",
            l2_transfer_side_stream_sms(
                io_backend, enable_load=True, enable_backup=True
            ),
        )
    elif has_host_pool_retraction and has_decode_radix_cache:
        # Explicit decode radix cache + host-pool retraction enables HiCache
        # write-through on tree_core, while enable_decode_hicache stays False
        # (no HiCache L2/L3 load_back). Async radix D2H can overlap forwards
        # regardless of overlap scheduling; only PP can also overlap
        # move_resumed H2D restores with both D2H and a microbatch forward.
        reserve_side_stream_sms(
            "l2_transfer",
            l2_transfer_side_stream_sms(
                io_backend, enable_load=is_pp, enable_backup=True
            ),
        )
    elif has_host_pool_retraction and runs_ahead:
        # Genuinely backup-only host-pool retraction (radix cache disabled)
        # shares tree_cache.cache_controller. Earlier pages on
        # device_to_host_stream can overlap an in-flight forward, whereas the
        # fenced last-page copy is serialized between forwards. Under PP,
        # move_resumed H2D restores can also overlap an in-flight microbatch
        # forward, but both retraction directions cannot simultaneously overlap
        # a forward (PP backups synchronize on the host, restore_kv_cache orders
        # schedule_stream—hence any subsequent backup's start_event—behind the
        # restore, and host-receive kernel restores run on forward_stream).
        # Under PP=1 overlap, kernel restores are serialized with forward_stream.
        backup_sms = l2_transfer_stream_block_quota(io_backend, is_load=False)
        retraction_sms = (
            max(
                l2_transfer_stream_block_quota(io_backend, is_load=True),
                backup_sms,
            )
            if is_pp
            else backup_sms
        )
        reserve_side_stream_sms("l2_transfer", retraction_sms)
    if has_decode_offload:
        # DecodeKVCacheOffloadManager owns a separate HiCacheController that
        # only submits async D2H writes.
        reserve_side_stream_sms(
            "l2_transfer_decode_offload",
            l2_transfer_side_stream_sms(
                io_backend, enable_load=False, enable_backup=True
            ),
        )


class L2TransferEngine:
    """Runs resolved device↔host transfers without owning cache state."""

    def __init__(self, io_backend: str):
        self.io_backend = io_backend
        if (
            io_backend == "direct"
            and device_module is torch.cuda
            and not envs.SGLANG_ENABLE_MLP_SYNC_METADATA_FILL.get()
        ):
            _warn_direct_without_metadata_kernels()
        self.device_to_host_stream = device_module.Stream()
        # Device-to-host copies that wait for another stream's queued work.
        self.fenced_device_to_host_stream = device_module.Stream()
        self.host_to_device_stream = device_module.Stream()
        # Index preparation runs here, never queued behind earlier copies: the
        # direct backend reads the device indices back on the host.
        self.index_stream = device_module.Stream()
        # Set inside `on_current_stream`: host-to-device submissions then run on
        # the caller's current stream instead of the engine's streams.
        self._h2d_on_current_stream = False

    @contextmanager
    def on_current_stream(self):
        """Run host-to-device submissions made inside the block on the caller's
        current stream, index preparation included, in order with the caller's
        other work there; the engine's own streams stay idle."""
        previous = self._h2d_on_current_stream
        self._h2d_on_current_stream = True
        try:
            yield
        finally:
            self._h2d_on_current_stream = previous

    @staticmethod
    def _resolve_device_indices(transfer: L2Transfer) -> torch.Tensor:
        """Resolve controller IDs into this pool's device-buffer indices.

        Call on the index stream after the producer event: a page move made
        before the submission is ordered before this translation, and one made
        after it waits for the copy's finish event.
        """
        translate = transfer.device_translate
        if translate is None:
            return transfer.device_indices
        original_device = transfer.device_indices.device
        # The direct backend supplies CPU indices even for a CUDA pool.
        # Translate alongside the v2p table, then restore the backend's device.
        indices = transfer.device_indices.to(
            getattr(transfer.device_pool, "device", original_device)
        ).contiguous()
        dcp_size = host_dcp_size(transfer)
        if dcp_size > 1:
            # The MLA host pool selects this rank and collapses logical IDs.
            # Translate in local virtual space, then preserve that widened
            # interface (including token order) for the host pool.
            resolved = (
                translate(controller_virtual_ids(transfer, indices)) * dcp_size
                + indices % dcp_size
            )
        else:
            resolved = translate(indices)
        return resolved.to(original_device)

    def _prepare_transfers(self, transfers: list[L2Transfer]) -> list[L2Transfer]:
        prepared = []
        for transfer in transfers:
            host_indices, device_indices = transfer.host_pool.prepare_transfer_indices(
                transfer.host_indices,
                self._resolve_device_indices(transfer),
                self.io_backend,
            )
            prepared.append(
                transfer._replace(
                    host_indices=host_indices,
                    device_indices=device_indices,
                )
            )
        return prepared

    @contextmanager
    def _submission(self, transfers, stream, transfer_key, start_event=None):
        start_event = self._start_event(start_event)
        ack_start, ack_finish, timing_enabled = make_timing_event_pair()
        completion = TransferCompletion(ack_start, ack_finish, timing_enabled)
        domains = shared_host_layout_domains(t.host_pool for t in transfers)
        for domain in domains:
            domain.acquire_layout()
        finish_recorded = False
        own_stream = stream in (
            self.host_to_device_stream,
            self.device_to_host_stream,
            self.fenced_device_to_host_stream,
        )
        # A caller's stream prepares indices in order with its own copies.
        index_stream = self.index_stream if own_stream else stream
        # The host layout keeps one finish event per key, and a newer event
        # covers an older one only on the same stream: a caller's stream keeps
        # its own entry beside the engine stream's.
        layout_key = (
            (id(self), transfer_key) if own_stream else (id(self), transfer_key, stream)
        )
        try:
            with device_module.stream(index_stream):
                # Index preparation can read producer-owned device indices. On its
                # own stream, a host read of them waits only for their producer,
                # never for copies queued earlier on the transfer stream.
                start_event.wait(index_stream)
                prepared = self._prepare_transfers(transfers)
                prepared_event = device_module.Event()
                prepared_event.record()
            with device_module.stream(stream):
                prepared_event.wait(stream)
                ack_start.record()
                yield prepared, completion
                ack_finish.record()
                finish_recorded = True
                self._record_stream(transfers + prepared, stream)
        except Exception:
            index_stream.synchronize()
            stream.synchronize()
            raise
        finally:
            for domain in reversed(domains):
                domain.release_layout(
                    ack_finish if finish_recorded else None, layout_key
                )

    def submit_device_to_host(
        self, transfers: list[L2Transfer], after_stream=None
    ) -> TransferCompletion:
        """Copy device rows to host slots, behind ``after_stream`` if given."""
        stream, transfer_key = self.device_to_host_stream, "device_to_host"
        if after_stream is not None:
            # A staged write-back reuses its pool's staging buffer: it keeps one stream.
            if not any(t.host_pool.can_use_write_back_jit for t in transfers):
                stream = self.fenced_device_to_host_stream
                transfer_key = "fenced_device_to_host"
            stream.wait_stream(after_stream)
        with self._submission(transfers, stream, transfer_key) as (
            transfers,
            completion,
        ):
            for transfer in transfers:
                transfer.host_pool.backup_from_device_all_layer_physical(
                    transfer.device_pool,
                    transfer.host_indices,
                    transfer.device_indices,
                    self.io_backend,
                )
        return completion

    def submit_host_to_device(
        self,
        transfers: list[L2Transfer],
        *,
        transfer_layer_id_max: int,
        start_event=None,
        on_layer_done=None,
    ) -> TransferCompletion:
        stream = (
            device_module.current_stream()
            if self._h2d_on_current_stream
            else self.host_to_device_stream
        )
        with self._submission(transfers, stream, "host_to_device", start_event) as (
            transfers,
            completion,
        ):
            primary = transfers[0] if transfers else None
            delay_cycles = envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.get()
            # Bind after physical translation. Each transfer owns its loader
            # even if several transfers use the same host pool.
            layer_loads = [
                (transfer, transfer.host_pool.make_host_to_device_layer_loader())
                for transfer in transfers
            ]

            def loads_of(layer_id: int, before_layers: bool) -> list:
                """(transfer, load, the pool's own layer id) of a layer."""
                loads = []
                for transfer, load in layer_loads:
                    local_layer_id = (
                        transfer.layer_mapper(layer_id)
                        if transfer.layer_mapper is not None
                        else layer_id
                    )
                    if (
                        transfer.before_layers != before_layers
                        or local_layer_id is None
                        or (
                            transfer is not primary
                            and transfer.layer_mapper is None
                            and layer_id >= transfer.host_pool.layer_num
                        )
                    ):
                        continue
                    loads.append((transfer, load, local_layer_id))
                return loads

            def run(loads: list) -> None:
                if delay_cycles:
                    torch.cuda._sleep(delay_cycles)
                for transfer, load, local_layer_id in loads:
                    load(
                        transfer.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        local_layer_id,
                        self.io_backend,
                        is_draft=transfer.is_draft,
                    )

            layer_ids = range(transfer_layer_id_max)
            if any(transfer.before_layers for transfer in transfers):
                for layer_id in layer_ids:
                    if loads := loads_of(layer_id, before_layers=True):
                        run(loads)
                # Layers with nothing else to load are in now. The last one stays last:
                # its completion is that of the whole transfer.
                ready = {
                    layer_id
                    for layer_id in layer_ids[:-1]
                    if not loads_of(layer_id, before_layers=False)
                }
                if on_layer_done is not None:
                    for layer_id in sorted(ready):
                        on_layer_done(layer_id)
                layer_ids = [i for i in layer_ids if i not in ready]
            for layer_id in layer_ids:
                run(loads_of(layer_id, before_layers=False))
                if on_layer_done is not None:
                    on_layer_done(layer_id)
        return completion

    @staticmethod
    def _start_event(start_event):
        if start_event is None:
            start_event = device_module.Event()
            start_event.record()
        return start_event

    @staticmethod
    def _record_stream(transfers: list[L2Transfer], stream, resolved=()) -> None:
        tensors = []
        for transfer in transfers:
            tensors.extend((transfer.host_indices, transfer.device_indices))
        # Keep temporary translated indices alive until the transfer completes.
        tensors.extend(resolved)
        for indices in tensors:
            if indices is not None and (
                indices.is_cuda or indices.device.type == "xpu"
            ):
                indices.record_stream(stream)
