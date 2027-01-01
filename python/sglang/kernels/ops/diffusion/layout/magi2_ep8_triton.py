# SPDX-License-Identifier: Apache-2.0
"""Single-node MAGI-2 Base EP8. Write directly into each peer's final layout."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _put(x, peers, rank, rows, RETURN: tl.constexpr, BLOCK: tl.constexpr):
    # Adjacent CTAs target different peers. A head pair is 1024 BF16 values.
    # Bound the peer writes so the local BF16 projections can make progress.
    for pid in tl.range(
        tl.program_id(0),
        tl.cdiv(rows * 1024, BLOCK) * 8,
        tl.num_programs(0),
        num_stages=3,
    ):
        peer = pid % 8
        offset = pid // 8 * BLOCK + tl.arange(0, BLOCK)
        dst = tl.multiple_of(tl.load(peers + peer).to(tl.pointer_type(tl.bfloat16)), 16)
        if RETURN:
            src_idx = peer * rows * 1024 + offset
            dst_idx = (offset // 1024 * 8 + rank) * 1024 + offset % 1024
        else:
            src_idx = (offset // 1024 * 8 + peer) * 1024 + offset % 1024
            dst_idx = rank * rows * 1024 + offset
        mask = offset < rows * 1024
        tl.store(dst + dst_idx, tl.load(x + src_idx, mask, 0.0), mask)


class Magi2EP8Exchange:
    """One private symmetric allocation shared by all blocks on one inference stream.

    The returned view is borrowed until the next exchange. The caller consumes
    both the routed input and the merge projection before reusing this storage.
    """

    def __init__(self, group):
        if dist.get_world_size(group) != 8:
            raise ValueError("MAGI-2 EP8 requires eight peers")
        self.group = group
        self.rank = dist.get_rank(group)
        self.buffer = None
        self.copy_stream = None

    def _reserve(self, rows, device):
        import torch.distributed._symmetric_memory as sym

        stream = torch.cuda.current_stream(device)
        if self.buffer is not None:
            if self.stream != stream:
                raise RuntimeError("MAGI-2 EP8 requires a single inference stream")
            if len(self.buffer) >= rows:
                return
            # All peers have consumed the old allocation before anyone frees it.
            self.handle.barrier()
            stream.synchronize()
            self.handle = self.buffer = None
        self.stream = stream
        self.buffer = sym.empty((rows, 8192), dtype=torch.bfloat16, device=device)
        self.handle = sym.rendezvous(self.buffer, self.group)
        ptrs = [
            self.handle.get_buffer(i, self.buffer.shape, self.buffer.dtype).data_ptr()
            for i in range(8)
        ]
        self.peers = torch.tensor(ptrs, device=device, dtype=torch.int64)

    def exchange(self, x, *, returning, beside):
        rows = x.numel() // 8192
        if (
            not 0 < rows <= (2**31 - 8192) // 8192
            or x.shape != ((rows * 8, 2, 512) if returning else (rows, 8192))
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError("Invalid MAGI-2 EP8 head layout")
        self._reserve(rows, x.device)
        if self.copy_stream is None:
            self.copy_stream = torch.cuda.Stream(device=x.device)
        # x and the borrowed buffer belong to the inference stream. Join before
        # either can be released, even if the independent branch raises.
        self.copy_stream.wait_stream(self.stream)
        with torch.cuda.stream(self.copy_stream):
            self.handle.barrier(channel=0)
            _put[(512,)](x, self.peers, self.rank, rows, returning, 2048, num_warps=4)
            self.handle.barrier(channel=1)
        try:
            result = beside()
        finally:
            self.stream.wait_stream(self.copy_stream)
        out = self.buffer[:rows]
        return (out if returning else out.view(-1, 2, 512)), result
