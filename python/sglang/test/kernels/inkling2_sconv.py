"""Inputs and the row-kernel reference for Inkling2's extend short-convolution tests."""

import torch
import triton

W = 4

# The batches the tiled kernel is checked on. Request 0 (cached) sits on the padding
# slot 0 and every other request continues from a cached state (see problem).
LENS = [
    (8192, 8192),
    (3, 2000, 5000, 1100),
    (1, 2, 3),
    (37,),
    # A cached request (even index, slot > 0) starting 2 rows before a tile (every
    # tile has 16 rows), which then needs its cache for one row only, and one
    # starting 1 row before.
    (6, 8, 30, 3, 20),
]
# (channels, dynamic weights); 96 leaves a column tail.
WIDTHS = [(4608, False), (128, True), (128, False), (96, False)]


def problem(lens, d, dtype, dynamic, seed=0):
    """x, weight, dynamic weights, conv-state cache and extend metadata for requests of
    lens rows."""
    torch.manual_seed(seed)
    tokens, batch = sum(lens), len(lens)
    x = torch.randn(tokens, d, device="cuda", dtype=dtype)
    if dynamic:
        weight = torch.randn(W, d, device="cuda")
        dyn = torch.randn(tokens, 1, W, device="cuda", dtype=torch.bfloat16)
    else:
        weight, dyn = torch.randn(d, W, device="cuda"), None
    cache = torch.randn(2 * batch + 3, W - 1, d, device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor(lens, device="cuda")
    meta = {
        # Request 0 (cached, see cache_mask) sits on the padding slot 0, which must not be read.
        "safe_idx": torch.cat(
            [
                torch.zeros(1, device="cuda", dtype=torch.long),
                torch.randperm(cache.shape[0] - 1, device="cuda")[: batch - 1] + 1,
            ]
        ),
        # Every other request continues from a cached state.
        "cache_mask": (torch.arange(batch, device="cuda") % 2 == 0).view(-1, 1, 1),
        "cu": torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]),
        "si": torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(
            lengths
        ),
    }
    return x, weight, dyn, cache, meta


def bits_equal(a, b):
    a, b = a.contiguous(), b.contiguous()
    return a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def row_kernel(x, weight, cache, meta, dyn):
    """The extend convolution on _sconv_kernel (one program per row), the reference."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    dynamic = dyn is not None
    width = weight.shape[0] if dynamic else weight.shape[1]
    head_dim = x.shape[1] // dyn.shape[1] if dynamic else x.shape[1]
    out = torch.empty_like(x)
    sconv._sconv_kernel[(x.shape[0], triton.cdiv(x.shape[1], 256))](
        x, weight, dyn, cache,
        meta["safe_idx"], meta["cache_mask"], meta["cu"], meta["si"],
        out, None, None, None, None, None, None, x.shape[0],
        x.stride(0), *weight.stride(), *cache.stride(),
        x.shape[1], width, head_dim, dynamic, False, False, True,
        (width * (2 if dynamic else 1) + 1) ** -0.5, 256,
        enable_fp_fusion=False,
    )  # fmt: skip
    return out


def convolutions(sconv, x, weight, cache, meta, dyn, attention, partial):
    """short_convolution's extend output: the convolution, then with the residual
    update inside a block (partial) and at a block's start (no partial)."""
    return [
        sconv.short_convolution(
            x,
            weight,
            cache,
            meta,
            dynamic_weights=dyn,
            attention=residual_attention,
            partial=residual_partial,
        )
        for residual_attention, residual_partial in (
            (None, None),
            (attention, partial),
            (attention, None),
        )
    ]


def check_residual_update(fused, boundary, attention, partial, conv):
    """The residual epilogue bitwise as residual_add (inside a block) and as
    attention + conv (at a block's start)."""
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add

    assert bits_equal(fused, residual_add(partial, attention, conv))
    assert bits_equal(boundary, attention + conv)


def check_against_row_kernel(sconv, lens, dtype, d, dynamic, *, epilogue=True):
    """short_convolution's extend path against the row kernel, bitwise, and with
    epilogue (ROCm only) its residual update too. Returns its outputs and the
    remaining arguments of convolutions."""
    x, weight, dyn, cache, meta = problem(lens, d, dtype, dynamic)
    want = row_kernel(x, weight, cache, meta, dyn)
    if not epilogue:
        got = sconv.short_convolution(x, weight, cache, meta, dynamic_weights=dyn)
        assert bits_equal(got, want)
        return [got], (x, weight, cache, meta, dyn)
    attention = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    partial = torch.randn(x.shape, device="cuda")
    outputs = convolutions(sconv, x, weight, cache, meta, dyn, attention, partial)
    got, fused, boundary = outputs
    assert bits_equal(got, want)
    check_residual_update(fused, boundary, attention, partial, want)
    return outputs, (x, weight, cache, meta, dyn, attention, partial)
