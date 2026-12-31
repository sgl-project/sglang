# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tier needs native free-ID transport, but never snapshots request rows."""
from .pagepool import PagePool, full_band


class TierPagePool(PagePool):
    """Startup-selected pool wrapper; allocation and free execute the ordinary PagePool methods unchanged."""

    def __init__(self, allocator, req_to_token, page_size: int, torch_mod=None):
        self.allocator = allocator
        self.band = full_band(allocator)
        self.window = allocator.target_window_pool() if self.band is not allocator else None
        self.req_to_token = req_to_token
        self.page_size = int(page_size)
        self.num_pages = int(getattr(self.band, "num_pages", 0) or self.band.size // self.page_size)
        self._torch = torch_mod
        self._cuda = torch_mod is not None and getattr(req_to_token, "is_cuda", False)
        self.device = getattr(req_to_token, "device", None)
        self.slow_frees = self.slow_snaps = 0
        if self._cuda:
            self._stage = torch_mod.empty((2 * self.num_pages + 8,), dtype=torch_mod.int64, pin_memory=True)
            self._stage_np = self._stage.numpy()
            self._stage_off = 0
            self._stage_ev = torch_mod.cuda.Event()
