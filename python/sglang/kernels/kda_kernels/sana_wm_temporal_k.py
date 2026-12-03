"""Four-tap bidirectional temporal filter on SANA-WM's dense K projection."""
import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32


@triton.jit
def _sana_temporal_k_kernel(
    X, Weight, Y, T: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
    BATCH_STRIDE: tl.constexpr, TOKEN_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    tile = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    spatial, channel = tile // C, tile % C
    frame = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    valid = spatial < S
    token = frame * S + spatial
    base = X + batch * BATCH_STRIDE + token.to(tl.int64) * TOKEN_STRIDE + channel
    w = Weight + channel * 4
    forward = tl.full((BLOCK,), 0, tl.float32)
    backward = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(3):
        delta = 3 - tap
        coeff = tl.load(w + tap, valid, other=0).to(tl.float32)
        prev = tl.load(base - delta * S * TOKEN_STRIDE, valid & (frame >= delta), other=0).to(tl.float32)
        next_frame = tl.load(base + delta * S * TOKEN_STRIDE, valid & (frame + delta < T), other=0).to(tl.float32)
        forward = tl.fma(prev, coeff, forward)
        backward = tl.fma(next_frame, coeff, backward)
    center = tl.load(base, valid, other=0).to(tl.float32)
    last = tl.load(w + 3, valid, other=0).to(tl.float32)
    forward = round_bf16_to_fp32(tl.fma(center, last, forward))
    backward = round_bf16_to_fp32(tl.fma(center, last, backward))
    shared_center = round_bf16_to_fp32(center * last)
    summed = round_bf16_to_fp32(forward + backward)
    dest = (batch * T * S + token) * C + channel
    tl.store(Y + dest, summed - shared_center, valid)


def temporal_k(x, weight, grid):
    batch, tokens, channels = x.shape
    time, height, width = grid
    spatial = height * width
    assert tokens == time * spatial and x.stride(-1) == 1
    assert x.dtype == weight.dtype == torch.bfloat16 and weight.shape == (channels, 1, 4) and weight.is_contiguous()
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block = 256
    _sana_temporal_k_kernel[(triton.cdiv(spatial * channels, block), time, batch)](
        x, weight, result, time, spatial, channels, x.stride(0), x.stride(1), block
    )
    return result
