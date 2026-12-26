# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.scala.arena_alloc import ScalaArenaStorage


def dense_arena_count() -> int:
    count = envs.SGLANG_SCALA_ARENA_COUNT.get()
    if count < 1:
        raise ValueError("SGLANG_SCALA_ARENA_COUNT must be positive")
    return count


class ScalaDenseMHATokenToKVPool(MHATokenToKVPool):
    """Native KV address space backed by ``arena_count`` alternating layer arenas.

    Logical layer ids remain unchanged. Layers assigned to the same arena
    expose the same address-stable tensor because SCALA serializes their use with
    READY/CONSUMED state words and fixed-stream FIFO order. The canonical copy of
    every layer's rows lives in pinned host storage with the same row geometry.

    The pool hooks ``_create_buffers`` rather than ``_create_buffers_normal`` so
    that quantized KV (which SGLang dispatches to ``_create_quantized_buffers``)
    flows through the same arena binding, with the recipe still owning its own
    packed-data, scale and workspace shapes.
    """

    scala_arenas = True

    @property
    def scala_device(self) -> torch.device:
        return self.scala_storage.device

    def scala_arena_bytes(self) -> int:
        return self.scala_storage.arena_bytes()

    def scala_host_bytes(self) -> int:
        return self.scala_storage.host_bytes()

    def set_scala_paged_state_layout(self, layout) -> None:
        self.scala_storage.layout = layout

    def scala_buffer_names(self) -> tuple[str, ...]:
        return tuple(self.scala_storage.arenas)

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        return self.scala_storage.get_cpu_copy(self.scala_storage.cpu_rows(indices))

    def load_cpu_copy(
        self, canonical_copy, indices, mamba_indices=None, req_pool_index=None
    ):
        self.scala_storage.load_cpu_copy(
            canonical_copy, self.scala_storage.cpu_rows(indices)
        )

    def scala_layer_buffers(self) -> dict[str, list[torch.Tensor]]:
        buffers = {"k_buffer": self.k_buffer, "v_buffer": self.v_buffer}
        if self.k_scale_buffer is not None:
            buffers["k_scale_buffer"] = self.k_scale_buffer
        if self.v_scale_buffer is not None:
            buffers["v_scale_buffer"] = self.v_scale_buffer
        return buffers

    def _create_buffers(self):
        self.arena_count = dense_arena_count()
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
        self.scala_storage = ScalaArenaStorage(
            arena_count=self.arena_count,
            arena_of_layer=tuple(i % self.arena_count for i in range(self.layer_num)),
            canonical_layers=self.layer_num,
        )
        bind = self.scala_storage.bind
        self.k_buffer = bind("k_buffer", self.k_buffer)
        self.v_buffer = bind("v_buffer", self.v_buffer)
        if self.k_scale_buffer is not None:
            self.k_scale_buffer = bind("k_scale_buffer", self.k_scale_buffer)
        if self.v_scale_buffer is not None:
            self.v_scale_buffer = bind("v_scale_buffer", self.v_scale_buffer)
        # Descriptors and data pointers were derived from the pre-alias buffers.
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    # Kept for callers that expect the historical single-slab attribute; the
    # arenas are no longer required to be one contiguous allocation.
    @property
    def canonical_k(self):
        return self.scala_storage.canonical["k_buffer"]

    @property
    def canonical_v(self):
        return self.scala_storage.canonical["v_buffer"]

    def get_kv_size_bytes(self):
        k = self.scala_storage.arenas["k_buffer"]
        v = self.scala_storage.arenas["v_buffer"]
        size = lambda ts: sum(t.numel() * t.element_size() for t in ts)  # noqa: E731
        return (size(k), size(v))

    def _pd_registerable_tensors(self) -> list[torch.Tensor]:
        # PD reads distinct logical layers, never the aliased compute arenas.
        return self.canonical_k.layers + self.canonical_v.layers

    def _clear_buffers(self):
        super()._clear_buffers()
        self.scala_storage.release()
