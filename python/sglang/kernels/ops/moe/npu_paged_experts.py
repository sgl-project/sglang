"""Page active local experts into fixed, expert-indexed FRACTAL_NZ slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _page_active(
    src, dst, counts, ROW: tl.constexpr, STRIPES: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    expert = pid // STRIPES
    if tl.load(counts + expert) > 0:
        base = expert.to(tl.int64) * ROW
        for tile in range(pid % STRIPES, ROW // BLOCK, STRIPES):
            off = base + tile * BLOCK + tl.arange(0, BLOCK)
            tl.store(dst + off, tl.load(src + off))


class _BytePointer:
    """Pass raw NZ bytes to Triton without a layout-changing view or cast."""

    dtype = torch.uint8

    def __init__(self, ptr, device):
        self.ptr = ptr
        self.device = device

    def data_ptr(self):
        return self.ptr


def npu_page_active(host, slots: torch.Tensor, counts: torch.Tensor):
    assert slots.device == host.device == counts.device
    assert counts.dtype in (torch.int32, torch.int64) and counts.is_contiguous()
    assert counts.numel() == slots.shape[0] == host.experts
    assert slots.nbytes == host.nbytes == slots.untyped_storage().nbytes()
    assert slots.storage_offset() == 0
    row = host.nbytes // host.experts
    block = 8192
    assert row % block == 0
    stripes = min(64, row // block)
    _page_active[(host.experts * stripes,)](
        host, _BytePointer(slots.data_ptr(), slots.device), counts, row, stripes, block
    )
