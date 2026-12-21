from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from functools import cache
from typing import Any, Callable, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.base import shared_host_layout_domains
from sglang.srt.mem_cache.pool_host.pagewise_l2 import (
    pagewise_enabled,
    pagewise_groups,
)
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


_SUBMIT_TIMING = os.environ.get("SGLANG_HICACHE_L2_SUBMIT_TIMING", "0") == "1"
_submit_stats: dict = {}
_submit_logged = [time.monotonic()]


def _record_submit(kind: str, seconds: float, transfers) -> None:
    """SGLANG_HICACHE_L2_SUBMIT_TIMING=1: CPU time of each L2 submit (index prep plus
    every copy and kernel launch), summarised every 30 s."""
    tokens = sum(int(t.host_indices.numel()) for t in transfers)
    st = _submit_stats.setdefault(kind, [])
    st.append((seconds, tokens))
    now = time.monotonic()
    if now - _submit_logged[0] < 30.0:
        return
    _submit_logged[0] = now
    parts = []
    for k in sorted(_submit_stats):
        v = sorted(x[0] for x in _submit_stats[k])
        toks = sum(x[1] for x in _submit_stats[k])
        parts.append(
            f"{k} n={len(v)} mean={1e3 * sum(v) / len(v):.2f}ms "
            f"p50={1e3 * v[len(v) // 2]:.2f}ms max={1e3 * v[-1]:.2f}ms tokens={toks}"
        )
    _submit_stats.clear()
    logger.info(
        "HiCache L2 submit timing (30 s, pagewise=%s): %s",
        pagewise_enabled(),
        "; ".join(parts),
    )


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

        Call on the index stream after the producer event. The HiCache pin
        source keeps the rows in place until the transfer is acknowledged.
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
        dcp_size = getattr(transfer.host_pool, "dcp_size", 1)
        if dcp_size > 1:
            # The MLA host pool selects this rank and collapses logical IDs.
            # Translate in local virtual space, then preserve that widened
            # interface (including token order) for the host pool.
            resolved = translate(indices // dcp_size) * dcp_size + indices % dcp_size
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
        own_stream = stream in (self.host_to_device_stream, self.device_to_host_stream)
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

    def submit_device_to_host(self, transfers: list[L2Transfer]) -> TransferCompletion:
        t0 = time.perf_counter() if _SUBMIT_TIMING else 0.0
        completion = self._submit_device_to_host(transfers)
        if _SUBMIT_TIMING:
            _record_submit("d2h", time.perf_counter() - t0, transfers)
        return completion

    def _submit_device_to_host(self, transfers: list[L2Transfer]) -> TransferCompletion:
        with self._submission(
            transfers, self.device_to_host_stream, "device_to_host"
        ) as (transfers, completion):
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
        t0 = time.perf_counter() if _SUBMIT_TIMING else 0.0
        completion = self._submit_host_to_device(
            transfers,
            transfer_layer_id_max=transfer_layer_id_max,
            start_event=start_event,
            on_layer_done=on_layer_done,
        )
        if _SUBMIT_TIMING:
            _record_submit("h2d", time.perf_counter() - t0, transfers)
        return completion

    @staticmethod
    def _local_layer(transfer, primary, layer_id):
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
            return None
        return local_layer_id

    def _load_pagewise(self, transfers, transfer_layer_id_max, on_layer_done) -> None:
        """Layers in a few groups: each pool copies whole page runs of a group's
        layers at once; the group's layer events follow its last copy."""
        primary = transfers[0] if transfers else None
        local = {
            layer_id: [self._local_layer(t, primary, layer_id) for t in transfers]
            for layer_id in range(transfer_layer_id_max)
        }
        active = [
            l
            for l in range(transfer_layer_id_max)
            if any(x is not None for x in local[l])
        ]
        groups = pagewise_groups()
        size = -(-len(active) // groups) if active else 0
        done = 0
        for g in range(0, len(active), max(size, 1)):
            group = active[g : g + size]
            for i, transfer in enumerate(transfers):
                ids = [local[l][i] for l in group if local[l][i] is not None]
                if not ids:
                    continue
                pool = transfer.host_pool
                ok = getattr(pool, "pagewise_load_ok", None)
                if ok is not None and ok(self.io_backend):
                    pool.load_to_device_layers_pagewise(
                        transfer.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        ids,
                        is_draft=transfer.is_draft,
                    )
                else:
                    for local_layer_id in ids:
                        pool.load_to_device_per_layer_physical(
                            transfer.device_pool,
                            transfer.host_indices,
                            transfer.device_indices,
                            local_layer_id,
                            self.io_backend,
                            is_draft=transfer.is_draft,
                        )
            if on_layer_done is not None:
                for layer_id in range(done, group[-1] + 1):
                    on_layer_done(layer_id)
            done = group[-1] + 1
        if on_layer_done is not None:
            for layer_id in range(done, transfer_layer_id_max):
                on_layer_done(layer_id)

    def _submit_host_to_device(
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
            if pagewise_enabled():
                self._load_pagewise(transfers, transfer_layer_id_max, on_layer_done)
                return completion
            primary = transfers[0] if transfers else None
            delay_cycles = envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.get()
            for layer_id in range(transfer_layer_id_max):
                if delay_cycles:
                    torch.cuda._sleep(delay_cycles)
                for transfer in transfers:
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
                    transfer.host_pool.load_to_device_per_layer_physical(
                        transfer.device_pool,
                        transfer.host_indices,
                        transfer.device_indices,
                        local_layer_id,
                        self.io_backend,
                        is_draft=transfer.is_draft,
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
