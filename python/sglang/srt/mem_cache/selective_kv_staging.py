"""Bounded staging for selected rows of a page-first packed MLA host pool."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock

import torch

from sglang.srt.utils.device import is_pin_memory_available


class GroupTransfer:
    """One submission for a whole top-k group, shared by its batch."""

    def __init__(self, layers, stream, module, row_bytes, timing):
        self.layers = layers
        self.row_bytes = row_bytes
        self.completed_layers = 0
        self.stream = stream
        self.module = module
        self.ready = {layer: Future() for layer in layers}
        self.timing = None
        if timing:
            from sglang.srt.mem_cache.l2_transfer import make_timing_event_pair

            start, end, timed = make_timing_event_pair()
            if timed:
                self.timing = start, end

    def record(self, layer):
        event = (
            self.timing[1]
            if self.timing and layer == self.layers[-1]
            else self.module.Event()
        )
        event.record()
        # A stream wait on an event that hasn't been recorded yet is a no-op.
        self.completed_layers += 1
        self.ready[layer].set_result(event)

    def wait(self, layer):
        event = self.ready[layer].result()
        event.wait()
        return event

    def on_worker_done(self, job):
        failure = job.exception()
        if failure is None:
            return
        # Wake every consumer, including early release waiting on the tail.
        for future in self.ready.values():
            if not future.done():
                error = RuntimeError("Failed to stage selected KV rows")
                error.__cause__ = failure
                future.set_exception(error)

    def synchronize(self):
        tail = self.ready[self.layers[-1]]
        if tail.exception() is not None:
            # A failed gather/scatter can have queued part of a layer.
            self.stream.synchronize()
        else:
            tail.result().synchronize()


class SelectiveKVStaging:
    def __init__(self, host, device, page_size, layer_count, chunk_size=4096):
        self.host = host.view(-1, host.shape[-1]).view(torch.uint8)
        self.device = device
        self.page_size = page_size
        self.layer_count = layer_count
        self.chunk_size = chunk_size
        self.device_module = torch.get_device_module(device.device)
        pin = is_pin_memory_available(device.device)
        width = self.host.shape[-1]
        self.rows = torch.empty(
            (2, chunk_size, width), dtype=torch.uint8, pin_memory=pin
        )
        self.indices = torch.empty((2, chunk_size), dtype=torch.int64, pin_memory=pin)
        self.row_done = [None, None]
        self.index_done = [None, None]
        self.row_cursor = 0
        self.index_cursor = 0
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kv-restore"
        )
        # Prefill worker and decode completion share the two pinned slots.
        self._lock = Lock()

    def _acquire(self, events, slot):
        event = events[slot]
        if event is not None:
            event.synchronize()
        elif self.device.device.type != "cpu":
            event = events[slot] = self.device_module.Event()
        return event

    def submit_group(self, host_rows, device_slots, layers, stream, *, timing):
        group = GroupTransfer(
            layers, stream, self.device_module, self.rows.shape[-1], timing
        )
        job = self._worker.submit(self._run_group, group, host_rows, device_slots)
        job.add_done_callback(group.on_worker_done)
        return group

    def _run_group(self, group, host_rows, device_slots):
        # Device selection and inference mode are thread-local.
        if self.device.device.type != "cpu":
            self.device_module.set_device(self.device.device)
        with torch.inference_mode(), self.device_module.stream(group.stream):
            if group.timing:
                group.timing[0].record()
            self.copy(host_rows, device_slots, group.layers, group.record)

    def _upload_indices(self, slots):
        slot = self.index_cursor % 2
        self.index_cursor += 1
        done = self._acquire(self.index_done, slot)
        try:
            pinned = self.indices[slot, : len(slots)]
            pinned.copy_(slots)
            return pinned.to(self.device.device, non_blocking=True, copy=True)
        finally:
            if done is not None:
                done.record()

    def copy(self, host_rows, device_slots, layers, on_layer_done=None):
        """Finish every chunk of a layer before publishing it to attention."""
        width = self.rows.shape[-1]
        with self._lock:
            base = (host_rows // self.page_size) * (self.layer_count * self.page_size)
            base += host_rows % self.page_size
            chunks = base.split(self.chunk_size)
            slots = device_slots.split(self.chunk_size)
            # Keep one device index vector per chunk for the entire group.
            indices = []
            for layer in layers:
                for i, rows in enumerate(chunks):
                    if layer == layers[0]:
                        indices.append(self._upload_indices(slots[i]))
                    self._copy_chunk(layer, rows, indices[i])
                if on_layer_done is not None:
                    on_layer_done(layer)
        return len(host_rows) * len(layers) * width

    def _copy_chunk(self, layer, base, indices):
        n, width = len(base), self.rows.shape[-1]
        row_slot = self.row_cursor % 2
        self.row_cursor += 1
        row_done = self._acquire(self.row_done, row_slot)
        try:
            torch.index_select(
                self.host,
                0,
                base + layer * self.page_size,
                out=self.rows[row_slot, :n],
            )
            values = self.rows[row_slot, :n].to(self.device.device, non_blocking=True)
        finally:
            # Only H2D reads the pinned slot. CPU gather can reuse it
            # while the device scatters from its own temporary tensor.
            if row_done is not None:
                row_done.record()
        self.device[layer].view(torch.uint8).view(-1, width).index_copy_(
            0, indices, values
        )

    def close(self):
        self._worker.shutdown(wait=True)
        for event in (*self.row_done, *self.index_done):
            if event is not None:
                event.synchronize()
