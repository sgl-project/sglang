# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical sequence state in pinned Grace DRAM.

One storage holds one state tensor of one family for every logical layer:
``buffer[layer_ordinal, row, ...]``.  Rows are indexed by the same physical
slot ids SGLang uses on the device (token slots for paged families, request
slots for recurrent families), so descriptors need no translation table.
"""

from __future__ import annotations

import ctypes
import logging

import torch

from sglang.srt.scala.numa import membind_to_gpu_node

logger = logging.getLogger(__name__)


class CanonicalHostStorage:
    def __init__(
        self,
        *,
        layer_count: int,
        rows: int,
        row_shape: tuple[int, ...],
        dtype: torch.dtype,
        pin_memory: bool = True,
    ) -> None:
        if layer_count <= 0 or rows <= 0:
            raise ValueError("SCALA canonical storage needs layers and rows")
        shape = (layer_count, rows, *row_shape)
        if not pin_memory:
            self.buffer = torch.zeros(shape, dtype=dtype, device="cpu")
            return

        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )
        from sglang.srt.mem_cache.pool_host.common import alloc_owned_host_tensor

        # Torch's pinned allocator can round a whole mirror up to the next
        # power of two. Pin exactly its bytes and let the last layer view own it.
        cudart = CudaRTLibrary()
        with membind_to_gpu_node() as node:
            self.buffer = alloc_owned_host_tensor(
                dims=shape,
                dtype=dtype,
                alloc=lambda nbytes: cudart.cudaHostAlloc(nbytes).value,
                free=lambda ptr: cudart.cudaFreeHost(ctypes.c_void_p(ptr)),
            ).zero_()
        if node is not None:
            logger.info(
                "SCALA canonical rows: %.1f GB pinned on NUMA node %d",
                self.buffer.numel() * self.buffer.element_size() / 1e9,
                node,
            )

    @classmethod
    def like(
        cls,
        arena: torch.Tensor,
        *,
        layer_count: int,
        pin_memory: bool = True,
    ) -> CanonicalHostStorage:
        """Mirror one arena tensor's geometry for every logical layer.

        Row count, row shape and dtype are read off the tensor the native
        allocator produced, so BF16, FP8 (uint8 store) and any future packed
        dtype are carried unchanged: SCALA never needs a dtype whitelist.
        """
        return cls(
            layer_count=layer_count,
            rows=arena.shape[0],
            row_shape=tuple(arena.shape[1:]),
            dtype=arena.dtype,
            pin_memory=pin_memory,
        )

    @property
    def layers(self) -> list[torch.Tensor]:
        return [self.buffer[ordinal] for ordinal in range(self.buffer.shape[0])]

    @property
    def nbytes(self) -> int:
        return self.buffer.numel() * self.buffer.element_size()
