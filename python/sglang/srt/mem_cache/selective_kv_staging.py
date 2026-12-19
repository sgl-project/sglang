"""Bounded staging for selected rows of a page-first packed MLA host pool."""

from __future__ import annotations

import torch

from sglang.srt.utils.device import is_pin_memory_available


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

    def _acquire(self, events, slot):
        event = events[slot]
        if event is not None:
            event.synchronize()
        elif self.device.device.type != "cpu":
            event = events[slot] = self.device_module.Event()
        return event

    def copy(self, host_rows, device_slots, layers):
        """Enqueue H2D and scatter on the caller's stream; return payload bytes."""
        copied = 0
        width = self.rows.shape[-1]
        for start in range(0, len(host_rows), self.chunk_size):
            rows = host_rows[start : start + self.chunk_size]
            n = len(rows)
            pages = rows // self.page_size
            base = pages * (self.layer_count * self.page_size) + rows % self.page_size
            index_slot = self.index_cursor % 2
            self.index_cursor += 1
            index_done = self._acquire(self.index_done, index_slot)
            try:
                self.indices[index_slot, :n].copy_(device_slots[start : start + n])
                indices = self.indices[index_slot, :n].to(
                    self.device.device, non_blocking=True
                )
            finally:
                if index_done is not None:
                    index_done.record()
            for layer in layers:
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
                    values = self.rows[row_slot, :n].to(
                        self.device.device, non_blocking=True
                    )
                    self.device[layer].view(torch.uint8).view(-1, width).index_copy_(
                        0, indices, values
                    )
                    copied += n * width
                finally:
                    # Also fence a partially submitted layer before buffer reuse.
                    if row_done is not None:
                        row_done.record()
        return copied

    def close(self):
        for event in (*self.row_done, *self.index_done):
            if event is not None:
                event.synchronize()
