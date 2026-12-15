# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.scala.arena_alloc import ScalaArenaAllocMixin

# The arena count also fixes DMA concurrency (arena.py opens one transfer stream
# per arena slot), so it is a tuning knob as well as an HBM one.
SCALA_ARENA_COUNT = int(os.environ.get("SGLANG_SCALA_ARENA_COUNT", "2"))

# Buffer lists a dense KV pool may expose. The unquantized path produces the
# first two; a quantized recipe adds its scale buffers. Anything absent is
# skipped, so one binding call covers every recipe.
_DENSE_BUFFERS = ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer")


class ScalaDenseMHATokenToKVPool(ScalaArenaAllocMixin, MHATokenToKVPool):
    """Native KV address space backed by ``arena_count`` alternating layer arenas.

    Logical layer ids remain unchanged. Layers with the same parity intentionally
    expose the same address-stable tensor because SCALA serializes their use with
    READY/CONSUMED state words and fixed-stream FIFO order. The canonical copy of
    every layer's rows lives in pinned host storage with the same row geometry.

    The pool hooks ``_create_buffers`` rather than ``_create_buffers_normal`` so
    that quantized KV (which SGLang dispatches to ``_create_quantized_buffers``)
    flows through the same arena binding, with the recipe still owning its own
    packed-data, scale and workspace shapes.
    """

    arena_count = SCALA_ARENA_COUNT

    def _create_buffers(self):
        if self.kv_cache_layout != "nhd":
            raise ValueError("SCALA supports only the native NHD KV layout")
        if self.head_dim != self.v_head_dim:
            raise ValueError("SCALA requires equal key and value head dimensions")
        if self.layer_num % self.arena_count:
            raise ValueError("SCALA requires layer_num divisible by arena_count")

        # Every native path sizes its per-layer lists from layer_num, so only
        # the arenas are allocated by narrowing it for this call. No dtype is
        # asserted: arenas and host mirrors take the geometry the path produced.
        layer_num = self.layer_num
        self.layer_num = self.arena_count
        try:
            super()._create_buffers()
        finally:
            self.layer_num = layer_num
        if self.native_k_scale_buffer is not None:
            raise ValueError("SCALA does not bind native FP4 KV scale buffers")
        self._scala_bind_arenas(_DENSE_BUFFERS)
        # Descriptors and data pointers were derived from the pre-alias buffers.
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    # Kept for callers that expect the historical single-slab attribute; the
    # arenas are no longer required to be one contiguous allocation.
    @property
    def canonical_k(self):
        return self._scala_canonical["k_buffer"]

    @property
    def canonical_v(self):
        return self._scala_canonical["v_buffer"]

    def get_kv_size_bytes(self):
        k = self._scala_arena_lists["k_buffer"]
        v = self._scala_arena_lists["v_buffer"]
        size = lambda ts: sum(t.numel() * t.element_size() for t in ts)  # noqa: E731
        return (size(k), size(v))

    def _pd_registerable_tensors(self) -> list[torch.Tensor]:
        # PD reads distinct logical layers, never the aliased compute arenas.
        return self.canonical_k.layers + self.canonical_v.layers

    def _clear_buffers(self):
        super()._clear_buffers()
        self._scala_release_arenas()
