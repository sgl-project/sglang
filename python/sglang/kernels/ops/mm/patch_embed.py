# SPDX-License-Identifier: Apache-2.0
"""Patch embedding as one layout pass plus a single matmul."""

import torch


def patch_embed(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Embed non-overlapping patches of ``x`` with ``weight``.

    ``x`` is ``[N, C, H, W]`` with ``H`` and ``W`` divisible by ``K``,
    ``weight`` is ``[O, C, K, K]`` and ``bias`` is optional ``[O]``. The
    convolution stem must have kernel == stride and no padding. Returns
    ``[N, H // K, W // K, O]``.
    """
    n, c, h, w = x.shape
    o, wc, kh, kw = weight.shape
    if kh != kw or wc != c:
        raise ValueError(f"weight must be [O, {c}, K, K], got {tuple(weight.shape)}")
    if h % kh or w % kw:
        raise ValueError(f"spatial size {(h, w)} is not divisible by kernel {kh}")

    if not x.is_contiguous():
        x = x.contiguous()
    k = kh
    gh, gw = h // k, w // k
    # Row order is (channel, kernel row, kernel col), matching weight.flatten(1).
    pat = (
        x.view(n, c, gh, k, gw, k)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(n * gh * gw, c * k * k)
    )
    wm = weight.reshape(o, c * k * k).t()
    if bias is None:
        out = torch.matmul(pat, wm)
    else:
        out = torch.addmm(bias.to(x.dtype), pat, wm)
    return out.view(n, gh, gw, o)
