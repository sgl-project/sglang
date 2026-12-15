"""Peer-memory kernels for DeepSeek V4.1 speculative decoding on four Hopper GPUs.

The caller owns the symmetric buffers and orders peer reads and writes.
These operations run with identical padded row counts on all four ranks.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.mhc_post_split_h import _mhc_post_split_h_kernel


@triton.jit
def _pull_head(a, b, c, d, out, offset, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = row * WIDTH + col + offset
    valid = col < WIDTH
    first = tl.load(a + index, valid, 0)
    second = tl.load(b + index, valid, 0)
    third = tl.load(c + index, valid, 0)
    fourth = tl.load(d + index, valid, 0)
    dest = out + row * WIDTH * 4 + col
    tl.store(dest, first, valid)
    tl.store(dest + WIDTH, second, valid)
    tl.store(dest + 2 * WIDTH, third, valid)
    tl.store(dest + 3 * WIDTH, fourth, valid)


@triton.jit
def _scatter_markov_latent(x, a, b, c, d, offset):
    row = tl.program_id(0)
    idx = row * 256 + tl.arange(0, 256)
    value = tl.load(x + idx)
    tl.store(a + offset + idx, value)
    tl.store(b + offset + idx, value)
    tl.store(c + offset + idx, value)
    tl.store(d + offset + idx, value)


def gather_vocabulary_shards(peers, out: torch.Tensor, rank: int) -> None:
    """Gather this rank's BF16 logits into a contiguous BF16 or FP32 output."""
    rows, vocab = out.shape
    width = vocab // 4
    _pull_head[(triton.cdiv(width, 256), rows)](
        *peers, out, rank * rows * width, WIDTH=width, BLOCK=256
    )


def scatter_markov_latent(latent: torch.Tensor, peers, rank: int) -> None:
    """Publish the local contiguous BF16 [batch, 256] latent to four peers."""
    bs = latent.shape[0]
    _scatter_markov_latent[(bs,)](latent, *peers, rank * bs * 256, num_warps=1)


def mhc_peer_post(peers, live, rank, residual, post, comb):
    """Read four BF16 expert partials in cyclic order and update local mHC rows."""
    rows = residual.shape[0]
    assert residual.shape == (rows, 4, 5120)
    assert residual.dtype == torch.bfloat16
    assert post.dtype == comb.dtype == torch.float32
    assert all(t.is_contiguous() for t in (residual, post, comb))
    output = torch.empty_like(residual)
    _mhc_post_split_h_kernel[(rows, 20)](
        peers[0],
        residual,
        post,
        comb,
        output,
        5120,
        256,
        peers[1],
        peers[2],
        peers[3],
        live,
        rank,
        rank * rows * 5120,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
