# SPDX-License-Identifier: Apache-2.0
"""Static, direct-indexed KVarN storage and its byte model."""

import logging
from dataclasses import dataclass

import torch

from sglang.srt.arg_groups.choices import KVARN_PRESETS
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)


def adaptive_kv_splits(context_len: int, page_size: int) -> int:
    """PR #31967 decode policy, based on graph table capacity, not live lengths."""
    pages = (context_len + page_size - 1) // page_size
    if pages < 16:
        return 1
    if pages <= 80:
        return 16
    return 32 if pages <= 256 else 64


@dataclass(frozen=True)
class KVarNLayout:
    layers: int
    heads: int
    queries: int
    dim: int
    requests: int
    chunk: int
    vbits: int
    group: int = 64
    splits: int = 8
    adaptive: bool = False
    verify_width: int = 0

    def __post_init__(self):
        if (
            self.dim not in (64, 128, 256)
            or self.group not in (64, 128)
            or self.vbits not in (2, 4)
        ):
            raise ValueError(
                "KVarN needs head dim 64/128/256, page size 64/128 and V2/V4"
            )
        if min(self.layers, self.heads, self.queries, self.requests, self.chunk) < 1:
            raise ValueError(
                "KVarN requires positive pool dimensions and chunked prefill"
            )
        if self.queries % self.heads or self.queries // self.heads > 16:
            raise ValueError("KVarN needs 1 to 16 query heads per KV head")
        if self.verify_width < 0:
            raise ValueError("Invalid KVarN verify width")
        if self.splits not in (1, 8, 16, 32, 64):
            raise ValueError("KVarN needs 1/8/16/32/64 splits")

    def decode_splits(self, batch_size: int, sm_count: int) -> int:
        # As in jtabet's single-stage path, avoid reduction when the head
        # grid alone already fills the GPU. Shapes stay fixed during replay.
        if self.adaptive and batch_size * self.heads > sm_count:
            return 1
        return self.splits

    @classmethod
    def from_config(cls, kvc, layers: int, *, draft_config=None):
        from sglang.srt.runtime_context import (
            get_parallel,
            get_schedule,
            max_speculative_num_draft_tokens,
        )

        config = draft_config or kvc.model_config
        schedule = get_schedule()
        if (
            config.v_head_dim != config.head_dim
            or kvc.use_mla_backend
            or kvc.is_hybrid_swa
        ):
            raise ValueError(
                "KVarN requires non-windowed MHA/GQA with equal K and V dimensions"
            )
        mode = envs.SGLANG_KVARN_DECODE_SPLITS.get()
        if mode not in {"auto", "1", "8", "16", "32", "64"}:
            raise ValueError(
                f"SGLANG_KVARN_DECODE_SPLITS must be auto, 1, 8, 16, 32 or 64, got {mode!r}"
            )
        splits = (
            adaptive_kv_splits(config.context_len, schedule.page_size)
            if mode == "auto"
            else int(mode)
        )
        bits, group = KVARN_PRESETS[kvc.kv_cache_dtype_str]
        if schedule.page_size != group:
            raise ValueError(f"KVarN preset requires page size {group}")
        tp = get_parallel().attn_tp_size
        total_kv = config.get_total_num_kv_heads()
        if max(tp, total_kv) % min(tp, total_kv):
            raise ValueError("KVarN requires evenly sharded or replicated KV heads")
        if config.get_num_attention_heads(1) % tp:
            raise ValueError("KVarN requires evenly sharded attention heads")
        width = (
            max_speculative_num_draft_tokens() or 0
            if not kvc.spec_algorithm.is_none()
            else 0
        )
        return cls(
            layers,
            config.get_num_kv_heads(tp),
            config.get_num_attention_heads(tp),
            config.head_dim,
            schedule.max_running_requests,
            max(
                schedule.max_prefill_tokens,
                schedule.chunked_prefill_size,
                schedule.max_running_requests * width,
            ),
            bits,
            group,
            splits=splits,
            adaptive=mode == "auto",
            verify_width=width,
        )

    @property
    def page_bytes(self) -> int:
        g, d = self.group, self.dim
        codes = g * d * (4 + self.vbits) // 8
        # K = two channel vectors + token factors, V = converse.
        scales = 2 * (3 * d + 3 * g)
        return self.layers * self.heads * (codes + scales)

    @property
    def workspace_bytes(self) -> int:
        rotations = (
            2
            * self.dim
            * (3 * self.queries + 2 * self.heads)
            * max(self.requests, self.chunk)
        )
        partial = 4 * self.requests * self.queries * self.splits * (self.dim + 2)
        return rotations + partial + 2 * self.dim**2

    @property
    def sink_slots(self):
        # At most one pinned first page per request, plus a bank for
        # retired prefixes and in-flight changes of request ownership.
        return 2 * (self.requests + 1)

    @property
    def directory_stride(self) -> int:
        # Triton specializes on 16-byte pointer alignment. Pad each layer's
        # int32 directory so layer-zero warmup covers every layer.
        entries = self.sink_slots + self.requests + 1
        return (entries + 3) // 4 * 4

    @property
    def fixed_bytes(self) -> int:
        tail = (
            4 * self.layers * (self.requests + 1) * self.heads * self.group * self.dim
        )
        sinks = 4 * self.layers * self.sink_slots * self.heads * self.group * self.dim
        directory = 4 * self.layers * self.directory_stride
        # Page zero for padding. Reserve a large-block rounding unit per
        # allocation (nine cache, six scratch, one rotation). The caching
        # allocator can hand out a larger block than tensor.nbytes.
        candidates = (
            4 * self.layers * self.requests * self.verify_width * self.heads * self.dim
        )
        allocator_slack = (16 + int(bool(self.verify_width))) * (2 << 20)
        return (
            self.page_bytes
            + tail
            + sinks
            + candidates
            + directory
            + self.workspace_bytes
            + allocator_slack
        )

    def capacity(self, budget: int) -> int:
        return max(0, (budget - self.fixed_bytes) // self.page_bytes) * self.group


class KVarNPool(KVCache):
    """Full pages use allocator IDs. Incomplete pages use private request rows.

    A new request starts at a page boundary even on a radix hit. It cannot
    read the previous owner's tail because every read is bounded by its own
    prefix length modulo group. Completed pages are written before sharing.
    """

    # The attention backend rotates and packs K/V before publishing pages.
    supports_fused_kv_store = False

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        *,
        layout: KVarNLayout,
        head_num: int,
        head_dim: int,
        start_layer=None,
        end_layer=None,
        enable_memory_saver=False,
        enable_kv_cache_copy=False,
        quant_method=None,
    ):
        if enable_memory_saver or enable_kv_cache_copy or quant_method is not None:
            raise ValueError("KVarN requires a static standalone cache")
        if (
            dtype not in (torch.float16, torch.bfloat16)
            or size <= 0
            or size % layout.group
        ):
            raise ValueError("KVarN requires aligned pages and FP16/BF16 compute")
        if (page_size, layer_num, head_num, head_dim) != (
            layout.group,
            layout.layers,
            layout.heads,
            layout.dim,
        ):
            raise ValueError("KVarN allocation differs from the budget geometry")
        super().__init__(
            size, page_size, dtype, layer_num, device, False, start_layer, end_layer
        )
        self.layout = layout
        self.head_num = head_num
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        pages = size // page_size + 1
        g, d = page_size, head_dim
        before = torch.cuda.memory_allocated(device)

        def allocate(bits: int, key: bool):
            common = (layer_num, pages, head_num)
            return (
                torch.empty(
                    (*common, g, d * bits // 8), dtype=torch.uint8, device=device
                ),
                torch.empty(
                    (*common, 2 * d + g if key else 2 * g + d),
                    dtype=torch.float16,
                    device=device,
                ),
                torch.empty(
                    (layer_num, layout.sink_slots, head_num, g, d),
                    dtype=torch.float16,
                    device=device,
                ),
                torch.empty(
                    (layer_num, layout.requests + 1, head_num, g, d),
                    dtype=torch.float16,
                    device=device,
                ),
            )

        # Per layer: physical page IDs, then 1-based slot IDs by request.
        self.sink_directory = torch.zeros(
            (layer_num, layout.directory_stride),
            dtype=torch.int32,
            device=device,
        )
        # One unpublished verification window per batch row. Graph replay
        # writes these stable addresses, never the shared prefix or private tail.
        self.candidates = torch.empty(
            (2, layer_num, layout.requests * layout.verify_width, head_num, d),
            device=device,
            dtype=torch.float16,
        )
        self.keys = allocate(4, True)
        self.values = allocate(layout.vbits, False)
        self._finalize_allocation_log(size)
        planned = layout.fixed_bytes + (pages - 1) * layout.page_bytes
        actual = torch.cuda.memory_allocated(device) - before
        self.allocated_bytes = actual
        self.planned_bytes = planned
        logger.info(
            "KVarN pool %d bytes allocated, %d planned including workspace",
            actual,
            planned,
        )
        if actual + layout.workspace_bytes > planned:
            raise RuntimeError("KVarN pool exceeds planned storage budget")

    def get_kv_size_bytes(self) -> tuple[int, int]:
        return (
            sum(x.nbytes for x in self.keys)
            + self.sink_directory.nbytes
            + self.candidates[0].nbytes,
            sum(x.nbytes for x in self.values) + self.candidates[1].nbytes,
        )

    def commit_verified(self, req, prefix, loc, accepted, width):
        """Publish the sampler-confirmed chain only, including its root."""
        from sglang.kernels.ops.attention.kvarn import commit_verified

        if not 0 < width <= self.layout.verify_width:
            raise ValueError("KVarN verify width exceeds reserved space")
        starts = torch.arange(req.numel(), device=req.device, dtype=torch.int32) * width
        end = prefix + accepted
        for idx in range(self.layout.layers):
            commit_verified(
                self.candidates[0, idx],
                self.candidates[1, idx],
                tuple(x[idx] for x in self.keys),
                tuple(x[idx] for x in self.values),
                self.req_to_token,
                req,
                end,
                starts,
                accepted,
                loc,
                width,
                self.sink_directory[idx],
                getattr(self, "kvarn_counts", None),
            )

    def get_kv_buffer(self, *args, **kwargs):
        raise RuntimeError("KVarN pages require the kvarn attention backend")

    get_key_buffer = get_kv_buffer
    get_value_buffer = get_kv_buffer
    set_kv_buffer = get_kv_buffer
