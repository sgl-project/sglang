# SPDX-License-Identifier: Apache-2.0
"""Lazy compilation shared by the Nomas DiT and PixelUMM decoder."""

from functools import cache

import torch


def can_fuse(x):
    return (
        x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
    )


@cache
def compiled_exact(fn):
    """Cache by module-level function, never by input tensor or shape."""
    # emulate_precision_casts keeps every intermediate rounding (BF16 storage
    # casts, separate FP32 multiply/add) so the fused kernel is bit-identical
    # to the eager sequence it replaces. Dynamic shapes cover segment lengths.
    return torch.compile(
        fn, dynamic=True, fullgraph=True, options={"emulate_precision_casts": True}
    )


@cache
def compiled_flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    # Never allow an eager quadratic-memory fallback after graph specialization.
    return torch.compile(flex_attention, dynamic=True, fullgraph=True)


@cache
def compiled_block_mask():
    from torch.nn.attention.flex_attention import create_block_mask

    # Eager create_block_mask materializes a Q_LEN x KV_LEN boolean tensor.
    # Compile the reduction so that only block-level metadata is materialized.
    # History length grows on every segment. Keep it symbolic; fullgraph also
    # prevents a graph break from silently executing the dense eager builder.
    return torch.compile(create_block_mask, dynamic=True, fullgraph=True)
