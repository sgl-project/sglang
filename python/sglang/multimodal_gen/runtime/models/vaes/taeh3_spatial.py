# SPDX-License-Identifier: Apache-2.0
"""Spatially distributed TAEH3 light decoding with full temporal context."""

import math

import torch

from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_replica_group,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Cover the standard TAEH3 convolutional receptive field and upsample alignment.
# Decode the halo for context, then retain only non-overlapping tile cores.
_TAEH3_TILE_HALO = 20
_TAEH3_SPATIAL_SCALE = 16


def _spatial_tiles(height, width, world):
    """At most one nonempty core per rank; minimize the largest halo input."""
    choices = []
    for rows in range(1, min(height, world) + 1):
        for cols in range(1, min(width, world // rows) + 1):
            ys = [i * height // rows for i in range(rows + 1)]
            xs = [i * width // cols for i in range(cols + 1)]
            read_h = max(
                min(height, y1 + _TAEH3_TILE_HALO) - max(0, y0 - _TAEH3_TILE_HALO)
                for y0, y1 in zip(ys, ys[1:])
            )
            read_w = max(
                min(width, x1 + _TAEH3_TILE_HALO) - max(0, x0 - _TAEH3_TILE_HALO)
                for x0, x1 in zip(xs, xs[1:])
            )
            aspect = abs(math.log((height / rows) / (width / cols)))
            choices.append(((-rows * cols, read_h * read_w, aspect), ys, xs))
    _, ys, xs = min(choices, key=lambda choice: choice[0])
    tiles = [
        (y0, y1, x0, x1) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])
    ]
    return tiles, len(ys) - 1, len(xs) - 1


def decode_taeh3_spatial(z, decode):
    """Decode halo tiles and return the assembled BCTHW video only on rank 0."""
    if z.ndim != 5 or z.shape[1] != 24 or min(z.shape) < 1:
        raise ValueError("TAEH3 expects nonempty normalized latents [B,24,T,H,W]")
    group = get_decode_parallel_group_coordinator()
    if group.ranks[0] != get_replica_group().ranks[0]:
        raise ValueError("TAEH3 decode root must match the replica output rank")
    if group.world_size == 1:
        return decode(z)
    rank = group.rank_in_group
    batch, _, _, height, width = z.shape
    tiles, rows, cols = _spatial_tiles(height, width, group.world_size)
    if rank == 0:
        logger.info(
            "TAEH3 spatial decode: %dx%d grid across %d ranks, "
            "halo=%d latent pixels, full temporal context; RGB assembled on rank0",
            rows,
            cols,
            group.world_size,
            _TAEH3_TILE_HALO,
        )
    core = None
    if rank < len(tiles):
        y0, y1, x0, x1 = tiles[rank]
        ry0 = max(0, y0 - _TAEH3_TILE_HALO)
        ry1 = min(height, y1 + _TAEH3_TILE_HALO)
        rx0 = max(0, x0 - _TAEH3_TILE_HALO)
        rx1 = min(width, x1 + _TAEH3_TILE_HALO)
        decoded = decode(z[..., ry0:ry1, rx0:rx1].contiguous())
        scale = _TAEH3_SPATIAL_SCALE
        if decoded.shape[-2:] != ((ry1 - ry0) * scale, (rx1 - rx0) * scale):
            raise ValueError("TAEH3 spatial decode requires the standard 16x decoder")
        # Own the core, so it cannot keep the large halo output alive.
        core = decoded[
            ...,
            (y0 - ry0) * scale : (y1 - ry0) * scale,
            (x0 - rx0) * scale : (x1 - rx0) * scale,
        ].clone(memory_format=torch.contiguous_format)
        del decoded

    # A small CPU metadata broadcast; RGB itself travels only owner->root.
    metadata = (int(core.shape[2]), core.dtype) if rank == 0 else None
    frames_t, dtype = group.broadcast_object(metadata, src=0)
    if rank != 0:
        if core is not None:
            if core.shape[2] != frames_t or core.dtype != dtype:
                raise ValueError("TAEH3 tile outputs disagree on frame count or dtype")
            group.send(core, dst=0)
        return None

    scale = _TAEH3_SPATIAL_SCALE
    frames = z.new_empty(
        (batch, 3, frames_t, height * scale, width * scale), dtype=dtype
    )
    for owner, (y0, y1, x0, x1) in enumerate(tiles):
        if owner == 0:
            tile = core
        else:
            tile = group.recv(
                torch.Size((batch, 3, frames_t, (y1 - y0) * scale, (x1 - x0) * scale)),
                dtype=dtype,
                src=owner,
            )
        frames[..., y0 * scale : y1 * scale, x0 * scale : x1 * scale].copy_(tile)
        del tile
        if owner == 0:
            core = None
    return frames
