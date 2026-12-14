"""Page packing for the SHM staging buffer."""

import numpy as np
import torch

from sglang.kernels.ops.kvcache.head_outer import copy_kv_head_outer
from sglang.kernels.ops.memory.ptr_table import make_ptr_table
from sglang.srt.disaggregation.common.staging_buffer import compute_head_slice_params
from sglang.srt.disaggregation.shm.ring import SLOT_BYTES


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
    def __init__(self, args, tp):
        sizes = args.kv_item_lens
        if not sizes or len(sizes) % 2 or len(set(sizes)) != 1 or min(sizes) <= 0:
            raise ValueError("SHM requires uniform K/V pages")
        self.item = int(sizes[0])
        self.stride = sum(sizes)
        self.capacity = min(args.kv_data_lens) // self.item
        if self.stride > SLOT_BYTES:
            raise ValueError("One KV page exceeds the SHM staging slot")
        self.heads = args.kv_head_num
        self.total_heads = args.total_kv_head_num
        self.page_size = args.page_size
        if (
            self.heads < 1
            or self.heads * tp != self.total_heads
            or self.item % (16 * self.heads * self.page_size)
            or len(sizes) != len(args.kv_data_ptrs)
            or any(not ptr or ptr % 16 for ptr in args.kv_data_ptrs)
        ):
            raise ValueError("SHM requires non-replicated KV and 16-byte aligned heads")
        self.head_bytes = self.item // (self.heads * self.page_size)
        self.bytes_per_head = self.stride // self.heads
        self.ptrs = make_ptr_table(
            args.kv_data_ptrs, device=f"cuda:{args.gpu_id}"
        ).view(torch.uint64)
        self.buffer = torch.empty(
            SLOT_BYTES, dtype=torch.uint8, device=f"cuda:{args.gpu_id}"
        )
        # Compile on the owning rank before accepting any transfers. Order
        # the pointer table upload before the worker starts using it.
        self.pack(np.empty(0, dtype=np.int32))
        torch.cuda.current_stream(args.gpu_id).synchronize()

    def _copy(self, pages, first, count, pack):
        if len(pages) and (pages.min() < 0 or pages.max() >= self.capacity):
            raise ValueError("Invalid local page index")
        # NumPy's empty arrays can have a zero stride, while TensorMatcher
        # expects a contiguous 1-D table even for the compile-only call.
        ids = (
            torch.from_numpy(np.ascontiguousarray(pages, dtype=np.int32)).to(
                self.buffer.device, non_blocking=True
            )
            if len(pages)
            else torch.empty(0, device=self.buffer.device, dtype=torch.int32)
        )
        copy_kv_head_outer(
            self.ptrs,
            ids,
            self.buffer,
            page_size=self.page_size,
            heads=self.heads,
            head_bytes=self.head_bytes,
            first=first,
            count=count,
            pack=pack,
        )

    def pack(self, pages):
        self._copy(pages, 0, self.heads, True)

    def unpack(self, pages, first, count):
        self._copy(pages, first, count, False)
