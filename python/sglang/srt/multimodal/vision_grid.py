# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch


def permute_inv(perm: torch.Tensor) -> torch.Tensor:
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return inv_perm


def compute_cu_seqlens_from_grid_numpy(grid_thw: torch.Tensor) -> torch.Tensor:
    """
    Compute cu_seqlens from grid_thw using NumPy.

    grid_thw: [T, 3] int tensor on CPU.
              columns: [repeat_count, H, W]
    Returns:
        cu_seqlens: 1D int32 tensor on CPU, shape [N + 1]
    """
    assert grid_thw.device.type == "cpu", (
        "compute_cu_seqlens_from_grid_numpy expects a CPU tensor"
    )
    arr = grid_thw.numpy()

    cu_seqlens = np.repeat(arr[:, 1] * arr[:, 2], arr[:, 0]).cumsum(
        axis=0, dtype=np.int32
    )
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
    cu_seqlens = torch.from_numpy(cu_seqlens)
    return cu_seqlens


@lru_cache(maxsize=1024)
def merge_block_positions(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
    hpos_ids = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
    h_div = h // spatial_merge_size
    w_div = w // spatial_merge_size
    hpos_ids = hpos_ids.reshape(
        h_div,
        spatial_merge_size,
        w_div,
        spatial_merge_size,
    )
    hpos_ids = hpos_ids.transpose(0, 2, 1, 3)
    hpos_ids = hpos_ids.flatten()

    wpos_ids = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
    wpos_ids = wpos_ids.reshape(
        h_div,
        spatial_merge_size,
        w_div,
        spatial_merge_size,
    )
    wpos_ids = wpos_ids.transpose(0, 2, 1, 3)
    wpos_ids = wpos_ids.flatten()

    return torch.from_numpy(np.stack([hpos_ids, wpos_ids], axis=-1))


def vision_position_ids(
    grid_thw: torch.Tensor | list[list[int]], spatial_merge_size: int
) -> torch.Tensor:
    """(h, w) rotary position of every patch, on the CPU.

    Patches are ordered as the vision towers pack them: merge blocks
    contiguous, and each frame of a video repeats its image's positions.
    """
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    pos_ids = []
    for t, h, w in grid_thw:
        base = merge_block_positions(h, w, spatial_merge_size)
        pos_ids.append(base if t == 1 else base.repeat(t, 1))
    return torch.cat(pos_ids, dim=0)


def vision_interpolation_grid(
    grid_thw: torch.Tensor | list[list[int]],
    spatial_merge_size: int,
    num_grid_per_side: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return merge-ordered interpolation coordinates and optional video gather indices."""
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    ts, hs, ws = zip(*(map(int, row) for row in grid_thw))
    frame_sizes = [h * w for h, w in zip(hs, ws)]
    sample_sizes = [t * size for t, size in zip(ts, frame_sizes)]

    # Deduplicate sizes on the host, but keep linspace rounding on the target device.
    sizes = sorted(set(hs) | set(ws))
    offsets = dict(zip(sizes, accumulate(sizes, initial=0)))
    coords = torch.cat(
        [torch.linspace(0, num_grid_per_side - 1, n, device=device) for n in sizes]
    )
    metadata = torch.tensor(
        [
            frame_sizes,
            sample_sizes,
            ws,
            list(accumulate(frame_sizes, initial=0))[:-1],
            list(accumulate(sample_sizes, initial=0))[:-1],
            [offsets[h] for h in hs],
            [offsets[w] for w in ws],
        ],
        dtype=torch.long,
        device="cpu",
    )
    pixels, lengths, widths, starts, video_starts, h_off, w_off = metadata.to(
        device, non_blocking=True
    ).unbind()

    # Visit blocks in output order so we never scatter full-width embeddings.
    m = spatial_merge_size
    image = torch.repeat_interleave(pixels, output_size=sum(frame_sizes))
    local = torch.arange(sum(frame_sizes), device=device) - starts[image]
    block = local // (m * m)
    blocks_per_row = widths[image] // m
    row = block // blocks_per_row * m + local // m % m
    col = block % blocks_per_row * m + local % m
    h_idxs = coords[h_off[image] + row]
    w_idxs = coords[w_off[image] + col]

    if all(t == 1 for t in ts):
        return h_idxs, w_idxs, None
    image = torch.repeat_interleave(lengths, output_size=sum(sample_sizes))
    local = torch.arange(sum(sample_sizes), device=device) - video_starts[image]
    return h_idxs, w_idxs, starts[image] + local % pixels[image]


def vision_window_index(
    grid_thw: torch.Tensor | list[list[int]],
    spatial_merge_size: int,
    window_size: int,
    patch_size: int,
) -> tuple[torch.Tensor, list[int]]:
    """Window attention order of the patches, on the CPU.

    Returns the permutation of merge blocks that makes each window's blocks
    contiguous, and the window boundaries in patches (``cu_seqlens``) without
    empty windows.
    """
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    merger_window = window_size // spatial_merge_size // patch_size
    merge_unit = spatial_merge_size**2
    window_index, cu_window_seqlens, offset = [], [0], 0
    for t, h, w in grid_thw:
        h, w = h // spatial_merge_size, w // spatial_merge_size
        pad_h = merger_window - h % merger_window
        pad_w = merger_window - w % merger_window
        index = torch.arange(t * h * w).reshape(t, h, w)
        index = torch.nn.functional.pad(index, (0, pad_w, 0, pad_h), value=-100)
        index = index.reshape(
            t,
            (h + pad_h) // merger_window,
            merger_window,
            (w + pad_w) // merger_window,
            merger_window,
        )
        index = index.permute(0, 1, 3, 2, 4).reshape(
            t, -1, merger_window, merger_window
        )
        seqlens = (index != -100).sum([2, 3]).reshape(-1)
        index = index.reshape(-1)
        window_index.append(index[index != -100] + offset)
        start = cu_window_seqlens[-1]
        for stop in (seqlens.cumsum(0) * merge_unit + start).tolist():
            if stop != cu_window_seqlens[-1]:
                cu_window_seqlens.append(stop)
        offset += t * h * w
    return torch.cat(window_index), cu_window_seqlens
