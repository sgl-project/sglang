# SPDX-License-Identifier: Apache-2.0
"""Batched pi0.5 action denoising over prefixes of different lengths.

Each request's valid prefix K/V is packed at a fixed row stride, and every
denoise step writes the request's action K/V right after its own prefix.
Attention then runs as variable-length flash attention, so neither prompt
padding nor masked-out cameras reach the kernel, and one CUDA graph per batch
size serves every mix of prefix lengths.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.prefix_cache import PrefixContext
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
)

logger = init_logger(__name__)


def ragged_attention_available(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.cuda is None:
        return False
    try:
        from torch.nn.attention import varlen  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.get_device_capability(device) >= (8, 0)


class VLARaggedPrefixCache:
    """Per-layer K/V buffers ``[batch * stride, kv_heads, head_dim]`` with valid rows first."""

    read_only = True

    def __init__(
        self,
        keys: list[torch.Tensor],
        values: list[torch.Tensor],
        *,
        batch_size: int,
        stride: int,
        action_len: int,
    ):
        device = keys[0].device
        self.keys = keys
        self.values = values
        self.batch_size = batch_size
        self.stride = stride
        self.action_len = action_len
        self.prefix_lens = torch.zeros(batch_size, dtype=torch.int64, device=device)
        self.seqused_k = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.write_index = torch.zeros(
            batch_size * action_len, dtype=torch.int64, device=device
        )
        self.cu_seq_q = torch.arange(
            0,
            (batch_size + 1) * action_len,
            action_len,
            dtype=torch.int32,
            device=device,
        )
        self.cu_seq_k = torch.arange(
            0, (batch_size + 1) * stride, stride, dtype=torch.int32, device=device
        )

    def load(self, prefix: PrefixContext) -> None:
        """Pack each row's valid prefix K/V to the start of its stride."""
        masks = prefix.prefix_pad_masks
        if masks.shape[0] != self.batch_size:
            raise ValueError("Ragged prefix batch size mismatch")
        lengths = masks.sum(dim=1)
        if int(lengths.max()) + self.action_len > self.stride:
            raise ValueError("Ragged prefix does not fit the configured stride")
        # Reuse the indices across layers so each K/V gather avoids a CUDA nonzero.
        rows, cols = masks.nonzero(as_tuple=True)
        ranks = (masks.cumsum(dim=1) - 1)[rows, cols]
        destination = rows * self.stride + ranks
        for layer, (key, value, _) in enumerate(prefix.past_key_values):
            # [batch, kv_heads, seq, dim] -> valid rows as [tokens, kv_heads, dim]
            self.keys[layer].index_copy_(0, destination, key[rows, :, cols])
            self.values[layer].index_copy_(0, destination, value[rows, :, cols])
        self.prefix_lens.copy_(lengths)
        self.seqused_k.copy_(lengths + self.action_len)
        offsets = torch.arange(self.action_len, device=masks.device)
        rows = torch.arange(self.batch_size, device=masks.device)
        self.write_index.copy_(
            ((rows * self.stride + lengths)[:, None] + offsets).reshape(-1)
        )

    def action_position_ids(self) -> torch.Tensor:
        offsets = torch.arange(self.action_len, device=self.prefix_lens.device)
        return self.prefix_lens[:, None] + offsets

    def attend(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """``query``/``key``/``value`` are ``[batch, heads, action_len, dim]``."""
        from torch.nn.attention.varlen import varlen_attn

        batch, heads, action_len, head_dim = query.shape
        key_buffer, value_buffer = self.keys[layer_idx], self.values[layer_idx]
        key_buffer.index_copy_(
            0, self.write_index, key.transpose(1, 2).reshape(-1, *key.shape[1::2])
        )
        value_buffer.index_copy_(
            0, self.write_index, value.transpose(1, 2).reshape(-1, *value.shape[1::2])
        )
        output = varlen_attn(
            query.transpose(1, 2).reshape(batch * action_len, heads, head_dim),
            key_buffer,
            value_buffer,
            self.cu_seq_q,
            self.cu_seq_k,
            action_len,
            self.stride,
            scale=scale,
            enable_gqa=key.shape[1] != heads,
            seqused_k=self.seqused_k,
        )
        return output.reshape(batch, action_len, heads * head_dim)


class VLARaggedDenoiseRunner:
    """One captured denoise step per batch size, sharing max-batch K/V buffers."""

    def __init__(
        self,
        *,
        num_layers: int,
        kv_heads: int,
        head_dim: int,
        stride: int,
        action_len: int,
        max_batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        use_cuda_graph: bool,
    ):
        shape = (max_batch_size * stride, kv_heads, head_dim)
        self._keys = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self._values = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.stride = stride
        self.action_len = action_len
        self.max_batch_size = max_batch_size
        self.use_cuda_graph = use_cuda_graph
        self._caches: dict[int, VLARaggedPrefixCache] = {}
        self._graphs: dict[int, tuple] = {}
        self._disabled: set[int] = set()
        self._capture_stream: torch.cuda.Stream | None = None
        self._graph_pool = None

    def cache(self, batch_size: int) -> VLARaggedPrefixCache:
        if batch_size > self.max_batch_size:
            raise ValueError("Ragged denoise batch exceeds the configured maximum")
        if batch_size not in self._caches:
            rows = batch_size * self.stride
            self._caches[batch_size] = VLARaggedPrefixCache(
                [key[:rows] for key in self._keys],
                [value[:rows] for value in self._values],
                batch_size=batch_size,
                stride=self.stride,
                action_len=self.action_len,
            )
        return self._caches[batch_size]

    def step(
        self,
        step_fn: Callable[..., torch.Tensor],
        cache: VLARaggedPrefixCache,
        position_ids: torch.Tensor,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = cache.batch_size
        if not self.use_cuda_graph or batch_size in self._disabled:
            return step_fn(cache, position_ids, x_t, timestep)
        try:
            captured = self._graphs.get(batch_size)
            if captured is None:
                captured = self._capture(step_fn, cache, position_ids, x_t, timestep)
                self._graphs[batch_size] = captured
            graph, static_positions, static_x, static_t, static_out = captured
            static_positions.copy_(position_ids)
            static_x.copy_(x_t)
            static_t.copy_(timestep)
            graph.replay()
            return static_out
        except Exception:
            self._disabled.add(batch_size)
            self._graphs.pop(batch_size, None)
            logger.warning(
                "VLA ragged denoise CUDA graph disabled for batch %d",
                batch_size,
                exc_info=True,
            )
            return step_fn(cache, position_ids, x_t, timestep)

    def _capture(self, step_fn, cache, position_ids, x_t, timestep):
        static_positions = position_ids.clone()
        static_x = x_t.clone()
        static_t = timestep.clone()
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=x_t.device)
        if self._graph_pool is None:
            self._graph_pool = get_or_create_global_graph_memory_pool(torch.cuda)
            set_graph_pool_id(self._graph_pool)
        torch.cuda.synchronize(x_t.device)
        with torch.cuda.stream(self._capture_stream), torch.inference_mode():
            step_fn(cache, static_positions, static_x, static_t)
        self._capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(graph, pool=self._graph_pool, stream=self._capture_stream),
            torch.inference_mode(),
        ):
            static_out = step_fn(cache, static_positions, static_x, static_t)
        self._capture_stream.synchronize()
        logger.info(
            "Captured VLA ragged denoise CUDA graph: batch=%d stride=%d",
            cache.batch_size,
            self.stride,
        )
        return graph, static_positions, static_x, static_t, static_out
