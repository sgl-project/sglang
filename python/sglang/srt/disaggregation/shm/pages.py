"""Page packing for the SHM staging buffer."""

import numpy as np
import torch

from sglang.srt.disaggregation.shm.ring import SLOT_BYTES
from sglang.srt.disaggregation.shm.transport import byte_view


def check_pool(pool):
    if (
        getattr(pool, "kv_cache_layout", None) != "nhd"
        or pool.dtype != torch.bfloat16
        or pool.head_dim != pool.v_head_dim
    ):
        raise ValueError(
            "SHM requires an NHD BF16 MHA/GQA KV pool with equal K/V head dimensions"
        )


class Pages:
    def __init__(self, args):
        sizes = args.kv_item_lens
        if not sizes or len(sizes) % 2 or len(set(sizes)) != 1 or min(sizes) <= 0:
            raise ValueError("SHM requires uniform K/V pages")
        self.item = int(sizes[0])
        self.stride = sum(sizes)
        self.capacity = min(args.kv_data_lens) // self.item
        if self.stride > SLOT_BYTES:
            raise ValueError("One KV page exceeds the SHM staging slot")
        self.rows = [
            byte_view(ptr, self.capacity * self.item, args.gpu_id).view(-1, self.item)
            for ptr in args.kv_data_ptrs
        ]
        self.buffer = torch.empty(
            SLOT_BYTES, dtype=torch.uint8, device=f"cuda:{args.gpu_id}"
        )

    def indices(self, pages):
        if len(pages) and (pages.min() < 0 or pages.max() >= self.capacity):
            raise ValueError("Invalid local page index")
        return torch.as_tensor(
            np.asarray(pages, dtype=np.int64), device=self.buffer.device
        )

    def _packed(self, count):
        return self.buffer[: count * self.stride].view(len(self.rows), count, self.item)

    def pack(self, pages):
        indices = self.indices(pages)
        for row, target in zip(self.rows, self._packed(len(pages))):
            torch.index_select(row, 0, indices, out=target)

    def unpack(self, pages):
        indices = self.indices(pages)
        for row, source in zip(self.rows, self._packed(len(pages))):
            row.index_copy_(0, indices, source)
