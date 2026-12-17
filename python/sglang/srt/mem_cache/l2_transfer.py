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


class L2TransferEngine:
    """Runs resolved device↔host transfers without owning cache state."""

    def __init__(self, io_backend: str, mla_host_dedup_ctx: Optional[Any] = None):
        self.io_backend = io_backend
        self.mla_host_dedup_ctx = mla_host_dedup_ctx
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
        # Under layer-striped MLA host dedup, local PCIe H2D copies run on
        # h2d_local_stream so all attention-TP ranks pull their owned 1/N layers
        # over parallel PCIe links simultaneously while host_to_device_stream
        # drains symmetric zero-SM NVLink P2P broadcasts layer-by-layer.
        self.h2d_local_stream = (
            device_module.Stream()
            if (
                mla_host_dedup_ctx is not None
                and getattr(mla_host_dedup_ctx, "layer_stripe_enabled", False)
            )
            else None
        )
        self._local_h2d_events: dict[int, Any] = {}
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
            if self.h2d_local_stream is not None:
                self.h2d_local_stream.synchronize()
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
        if (
            self.mla_host_dedup_ctx is not None
            and self.mla_host_dedup_ctx.is_dummy_rank
        ):
            with self._submission([], stream, transfer_key) as (_, completion):
                pass
            return completion
        active_transfers = [
            t for t in transfers if not getattr(t.host_pool, "_is_dummy", False)
        ]
        if not active_transfers:
            with self._submission([], stream, transfer_key) as (_, completion):
                pass
            return completion
        with self._submission(active_transfers, stream, transfer_key) as (
            prepared_transfers,
            completion,
        ):
            for transfer in prepared_transfers:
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
        dedup = self.mla_host_dedup_ctx
        broadcaster = dedup.broadcaster if dedup is not None else None
        is_dummy = dedup.is_dummy_rank if dedup is not None else False
        raw_transfers = transfers
        with self._submission(transfers, stream, "host_to_device", start_event) as (
            transfers,
            completion,
        ):
            primary = transfers[0] if transfers else None
            delay_cycles = envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.get()
            bcast_prepared = None
            include_target_kv = False
            include_target_idx = False
            include_draft_kv_pools: set[int] = set()
            include_draft_idx_pools: set[int] = set()
            if (
                broadcaster is not None
                and primary is not None
                and primary.device_indices.numel() > 0
            ):
                from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

                bcast_prepared = broadcaster.prepare_broadcast(
                    primary.device_indices, stream
                )
                for transfer in transfers:
                    is_idx = isinstance(transfer.host_pool, DSAIndexerPoolHost)
                    if transfer.is_draft:
                        if is_idx:
                            include_draft_idx_pools.add(id(transfer.device_pool))
                        else:
                            include_draft_kv_pools.add(id(transfer.device_pool))
                    elif transfer.device_pool is broadcaster.device_pool:
                        if is_idx:
                            include_target_idx = True
                        else:
                            include_target_kv = True

            use_dual_h2d = (
                self.h2d_local_stream is not None
                and not self._h2d_on_current_stream
                and not is_dummy
                and bcast_prepared is not None
            )
            if use_dual_h2d:
                if (include_draft_kv_pools or include_draft_idx_pools) and (
                    transfer_layer_id_max != broadcaster.layer_num
                ):
                    raise AssertionError(
                        "Dual-stream H2D draft layer mapping mismatch: "
                        f"transfer_layer_id_max={transfer_layer_id_max} != "
                        f"broadcaster.layer_num={broadcaster.layer_num}"
                    )
                self.h2d_local_stream.wait_stream(stream)
                recorded_local_layers: set[int] = set()
                with device_module.stream(self.h2d_local_stream):
                    for layer_id in range(transfer_layer_id_max):
                        launched = False
                        for transfer in transfers:
                            if getattr(transfer.host_pool, "_is_dummy", False):
                                continue
                            local_layer_id = (
                                transfer.layer_mapper(layer_id)
                                if transfer.layer_mapper is not None
                                else layer_id
                            )
                            if local_layer_id is None or (
                                transfer is not primary
                                and transfer.layer_mapper is None
                                and layer_id >= transfer.host_pool.layer_num
                            ):
                                continue
                            owns_fn = getattr(
                                transfer.host_pool, "owns_transfer_layer", None
                            )
                            if owns_fn is not None and not owns_fn(
                                local_layer_id, is_draft=transfer.is_draft
                            ):
                                continue
                            transfer.host_pool.load_to_device_per_layer_physical(
                                transfer.device_pool,
                                transfer.host_indices,
                                transfer.device_indices,
                                local_layer_id,
                                self.io_backend,
                                is_draft=transfer.is_draft,
                            )
                            launched = True
                        if launched:
                            ev = self._local_h2d_events.get(layer_id)
                            if ev is None:
                                ev = device_module.Event()
                                self._local_h2d_events[layer_id] = ev
                            ev.record(self.h2d_local_stream)
                            recorded_local_layers.add(layer_id)

                for layer_id in range(transfer_layer_id_max):
                    if delay_cycles:
                        torch.cuda._sleep(delay_cycles)
                    if layer_id in recorded_local_layers:
                        stream.wait_event(self._local_h2d_events[layer_id])
                    broadcaster.broadcast_loaded_layer(
                        layer_id,
                        bcast_prepared,
                        include_target_kv=include_target_kv,
                        include_target_idx=include_target_idx,
                        include_draft_kv_pools=include_draft_kv_pools,
                        include_draft_idx_pools=include_draft_idx_pools,
                    )
                    if on_layer_done is not None:
                        on_layer_done(layer_id)
                stream.wait_stream(self.h2d_local_stream)
                self._record_stream(raw_transfers + transfers, self.h2d_local_stream)
            else:
                for layer_id in range(transfer_layer_id_max):
                    if delay_cycles:
                        torch.cuda._sleep(delay_cycles)
                    if not is_dummy:
                        for transfer in transfers:
                            if getattr(transfer.host_pool, "_is_dummy", False):
                                continue
                            local_layer_id = (
                                transfer.layer_mapper(layer_id)
                                if transfer.layer_mapper is not None
                                else layer_id
                            )
                            if local_layer_id is None or (
                                transfer is not primary
                                and transfer.layer_mapper is None
                                and layer_id >= transfer.host_pool.layer_num
                            ):
                                continue
                            owns_fn = getattr(
                                transfer.host_pool, "owns_transfer_layer", None
                            )
                            if owns_fn is not None and not owns_fn(
                                local_layer_id, is_draft=transfer.is_draft
                            ):
                                continue
                            transfer.host_pool.load_to_device_per_layer_physical(
                                transfer.device_pool,
                                transfer.host_indices,
                                transfer.device_indices,
                                local_layer_id,
                                self.io_backend,
                                is_draft=transfer.is_draft,
                            )
                    if bcast_prepared is not None:
                        broadcaster.broadcast_loaded_layer(
                            layer_id,
                            bcast_prepared,
                            include_target_kv=include_target_kv,
                            include_target_idx=include_target_idx,
                            include_draft_kv_pools=include_draft_kv_pools,
                            include_draft_idx_pools=include_draft_idx_pools,
                        )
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
