# SPDX-License-Identifier: Apache-2.0
"""Seamless (wrap-around) VAE edges, for images that tile.

A request with ``vae_seamless`` has the VAE see the image as periodic: the
input of an encode or decode is extended by wrapping its outer edges around,
and the extension is cropped from the result. The VAE's own zero padding then
only reaches the cropped ring. This is unrelated to ``--vae-tiling``, which
splits one decode into tiles to bound its memory.

The pad and crop follow ComfyUI's ``seamless_pad`` / ``seamless_crop``, which its
``SeamlessTilingVAE`` node turns on:
https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy/sd.py#L1302-L1316
https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy_extras/nodes_seamless.py#L31
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.multimodal_gen.configs.sample.vae_seamless import (
    NOT_SEAMLESS,
    SeamlessAxes,
    parse_vae_seamless,
)

# Latent cells wrapped around each seamless edge; wider than the receptive
# field of the image VAEs in use, and ComfyUI's ``SEAMLESS_PAD``:
# https://github.com/comfyanonymous/ComfyUI/blob/d54bc8caa78b93b53f1c04a6e807331fa6d2922d/comfy/sd.py#L512
SEAMLESS_PAD_CELLS = 18

_seamless_axes: ContextVar[SeamlessAxes] = ContextVar(
    "vae_seamless_axes", default=NOT_SEAMLESS
)


@contextmanager
def use_vae_seamless(value: str | None) -> Iterator[None]:
    token = _seamless_axes.set(parse_vae_seamless(value))
    try:
        yield
    finally:
        _seamless_axes.reset(token)


def current_vae_seamless() -> SeamlessAxes:
    return _seamless_axes.get()


def seamless_pad(x: torch.Tensor, axes: SeamlessAxes, pad: int) -> torch.Tensor:
    """Wrap ``pad`` cells around each seamless edge of the last two (H, W) dims.

    Indexing is modular, so an image narrower than the pad wraps more than once.
    """
    for dim, wrap in zip((-2, -1), axes):
        if wrap:
            size = x.shape[dim]
            index = torch.arange(-pad, size + pad, device=x.device) % size
            x = x.index_select(dim, index)
    return x


def seamless_crop(x: torch.Tensor, axes: SeamlessAxes, pad: int) -> torch.Tensor:
    """Drop the ``pad`` cells ``seamless_pad`` added, at this tensor's scale."""
    if not any(axes):
        return x
    for dim, wrap in zip((-2, -1), axes):
        if wrap:
            x = x.narrow(dim, pad, x.shape[dim] - 2 * pad)
    return x.contiguous()
