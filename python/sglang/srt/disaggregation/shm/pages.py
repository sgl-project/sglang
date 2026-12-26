"""Use the common PD staging kernels with one logical row per KV head and buffer."""

import numpy as np
import torch
import triton
from sglang.kernels.ops.memory.ptr_table import make_ptr_table
from sglang.srt.disaggregation.common.staging_buffer import (
    _fused_gather_to_staging_kernel,
    _launch_scatter,
    compute_head_slice_params,
)
from sglang.srt.disaggregation.shm.ring import SLOT_BYTES
from sglang.srt.environ import envs


def check_pool(pool):
    if (
        getattr(pool, "kv_cache_layout", None) != "nhd"
        or pool.dtype != torch.bfloat16
        or pool.head_dim != pool.v_head_dim
    ):
        raise ValueError(
            "SHM requires an NHD BF16 MHA/GQA KV pool with equal K/V head dimensions"
        )


def head_slice(p_tp, d_tp, p_rank, d_rank, total_heads):
    """Only the TP pairs selected by the common bootstrap mapping may write."""
    if (
        p_tp not in (1, 2)
        or d_tp not in (1, 2)
        or total_heads < 1
        or total_heads % max(p_tp, d_tp)
        or not 0 <= p_rank < p_tp
        or not 0 <= d_rank < d_tp
        or (p_tp == d_tp and p_rank != d_rank)
    ):
        raise ValueError("Expected matching TP1/TP2 shards with no KV replication")
    start, count, target, _ = compute_head_slice_params(
        p_tp, d_tp, p_rank, d_rank, total_heads
    )
    return start, count, target


class Pages:
    """One pack per chunk, one contiguous range per destination rank.

    A staging row normally addresses all heads of a layer. Point each row
    at one head of one K/V buffer instead, ordered by (head, buffer).
    The full NHD token stride is unchanged. This yields the v2 payload
    without a transpose or a separate SHM kernel.
    """

    def __init__(self, args, tp):
        sizes = args.kv_item_lens
        self.nbuf = len(sizes)
        self.heads = args.kv_head_num
        self.total_heads = args.total_kv_head_num
        self.page_size = args.page_size
        if (
            not sizes
            or self.nbuf % 2
            or len(set(sizes)) != 1
            or min(sizes) <= 0
            or len(args.kv_data_ptrs) != self.nbuf
            or len(args.kv_data_lens) != self.nbuf
            or self.page_size <= 0
            or self.heads < 1
            or self.heads * tp != self.total_heads
            or sizes[0] % (self.heads * self.page_size * 16)
            or any(not ptr or ptr % 16 for ptr in args.kv_data_ptrs)
        ):
            raise ValueError(
                "SHM requires uniform, aligned pages without head replication"
            )
        self.item = int(sizes[0])
        self.stride = self.item * self.nbuf
        self.capacity = min(args.kv_data_lens) // self.item
        if self.stride > SLOT_BYTES:
            raise ValueError("One KV page exceeds the SHM staging slot")
        self.head_bytes = self.item // (self.heads * self.page_size)
        self.bytes_per_head = self.stride // self.heads
        device = torch.device("cuda", args.gpu_id)
        self.ptrs = make_ptr_table(
            [
                ptr + h * self.head_bytes
                for h in range(self.heads)
                for ptr in args.kv_data_ptrs
            ],
            device=device,
        )
        self.offset = torch.zeros(1, dtype=torch.int64, device=device)
        self.buffer = torch.empty(SLOT_BYTES, dtype=torch.uint8, device=device)
        # The transfer thread runs on a different stream.
        self.ready = torch.cuda.current_stream(device).record_event()

    def _copy(self, pages, first, count, *, pack):
        if first < 0 or count < 1 or first + count > self.heads:
            raise ValueError("Invalid SHM head interval")
        if not len(pages):
            return
        if len(pages) * self.bytes_per_head * count > SLOT_BYTES:
            raise ValueError("SHM slice exceeds the staging slot")
        if pages.min() < 0 or pages.max() >= self.capacity:
            raise ValueError("Invalid local page index")

        torch.cuda.current_stream(self.buffer.device).wait_event(self.ready)
        indices = torch.from_numpy(np.ascontiguousarray(pages, dtype=np.int64)).to(
            self.buffer.device, non_blocking=True
        )
        rows = count * self.nbuf
        ptrs = self.ptrs.narrow(0, first * self.nbuf, rows)
        tokens = len(pages) * self.page_size
        stride = self.heads * self.head_bytes
        row_bytes = tokens * self.head_bytes
        if pack:
            _fused_gather_to_staging_kernel[(rows, triton.cdiv(row_bytes, 1024))](
                ptrs,
                indices,
                self.buffer,
                tokens,
                stride,
                0,
                row_bytes,
                ELEMS_PER_TOKEN=self.head_bytes,
                PAGE_SIZE=self.page_size,
                BLOCK_SIZE=1024,
                ELEMS_PER_16B=16,
                ALIGNED_16=True,
            )
        else:
            # Each arrival represents one writer. Its head range is already
            # selected in the pointer table, so the kernel offset is zero.
            _launch_scatter(
                ptrs,
                indices,
                self.buffer,
                self.offset,
                tokens,
                stride,
                row_bytes,
                elems_per_token=self.head_bytes,
                page_size=self.page_size,
                num_layers_x2=rows,
                num_writers=1,
                ctas=envs.SGLANG_PLB_SCATTER_CTAS.get(),
                elems_per_16b=16,
                aligned_16=True,
            )

    def pack(self, pages):
        self._copy(pages, 0, self.heads, pack=True)

    def unpack(self, pages, first, count):
        self._copy(pages, first, count, pack=False)
