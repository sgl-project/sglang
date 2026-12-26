"""Sum two token-order partials directly into the local zigzag CP shard."""

import torch
import triton
import triton.language as tl


@triton.jit
def _zigzag_reduce_scatter(
    local, peer, indices, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) // (WIDTH // BLOCK)
    col = tl.program_id(0) % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(indices + row)
    # A negative source denotes physical CP padding.
    offset = tl.maximum(src, 0) * WIDTH + col
    x = tl.load(local + offset)
    y = tl.load(peer + offset)
    value = x.to(tl.float32) + y.to(tl.float32)
    tl.store(out + row * WIDTH + col, tl.where(src >= 0, value, 0.0))


def zigzag_reduce_scatter(
    local: torch.Tensor, peer: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """The caller publishes both buffers and fences reuse after peer reads."""
    width = local.shape[1]
    block = 512
    assert width % block == 0
    out = local.new_empty((indices.numel(), width))
    if indices.numel():
        _zigzag_reduce_scatter[(indices.numel() * (width // block),)](
            local, peer, indices, out, width, block
        )
    return out
