# SPDX-License-Identifier: Apache-2.0
# MiniMax H3 visual VAE: 3D causal CNN encoder + ViT3D decoder (inference-only bundle).
from __future__ import annotations

import functools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import List, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models import ModelMixin
from diffusers.utils import logging
from PIL import Image

from sglang.kernels.ops.diffusion import (
    can_use_minimax_h3_vae_temporal_blend_write,
    h3_vae_assemble_tiles,
    minimax_h3_vae_temporal_blend_write,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
from sglang.multimodal_gen.runtime.distributed import (
    get_decode_parallel_group_coordinator,
    get_decode_parallel_rank,
    get_decode_parallel_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.platforms import current_platform

from .batching import decode_windows, forward_many
from .processor import (
    VAEProcessor,
    get_denormalize_transform,
    get_normalize_transform,
)
from .vae_cnn import EncoderFCN3D
from .vae_vit import ViT2DDecoder, ViT3DDecoder

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# The temporal blend write reproduces the eager chain bit for bit, so it runs
# at every quality level. The gate verifies that against the live eager
# dispatch on first sight and falls back for good on a mismatch. The blend
# arithmetic only runs with a previous window, so the gate is keyed by that:
# a plain copy cannot vouch for a blend.
_TEMPORAL_BLEND_FUSION = BitExactFusionGate(
    "MiniMax-H3 VAE temporal blend write", per_signature=True
)

# A window's tiles are blended, cropped and placed by about eight launches a
# tile; one kernel runs the same FP32 arithmetic per canvas pixel. Verified on
# first sight per layout, like the temporal blend write.
_TILE_ASSEMBLE_FUSION = BitExactFusionGate(
    "MiniMax-H3 VAE tile assembly", per_signature=True
)


class _TileStackOOMError(Exception):
    """Temporary OOM while materializing a fallback tile stack on one call."""


def _shared_tiles_view(
    tiles: list[torch.Tensor],
) -> tuple[torch.Tensor, tuple[int, ...] | None] | None:
    """Return a zero-copy ``(backing_tiles, tile_order)`` view when every tile
    is a contiguous slice of one shared backing buffer, or ``None`` otherwise.

    Callers validate that all ``tiles`` share the same shape, dtype and device.
    Covers both 1-GPU batched decode (consecutive row-major slices,
    ``tile_order=None``) and multi-GPU ``all_gather`` decode (owner-interleaved
    slices of ``gathered``, including padded ranks, with a ``tile_order`` slot
    map), avoiding a full-window FP32 ``torch.stack`` allocation.
    """
    if not tiles:
        return None
    first = tiles[0]
    tile_numel = first.numel()
    tile_bytes = tile_numel * first.element_size()
    if tile_bytes <= 0:
        return None
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    ptrs: list[int] = []
    for tile in tiles:
        if not tile.is_contiguous() or tile.untyped_storage().data_ptr() != storage_ptr:
            return None
        ptrs.append(tile.data_ptr())
    min_ptr = min(ptrs)
    slots: list[int] = []
    min_index = 0
    max_slot = 0
    is_identity = True
    for idx, ptr in enumerate(ptrs):
        offset = ptr - min_ptr
        if offset % tile_bytes != 0:
            return None
        slot = offset // tile_bytes
        if slot == 0:
            min_index = idx
        if slot > max_slot:
            max_slot = slot
        if slot != idx:
            is_identity = False
        slots.append(slot)
    n_slots = max_slot + 1
    min_tile = tiles[min_index]
    end_bytes = min_tile.storage_offset() * first.element_size() + n_slots * tile_bytes
    if end_bytes > storage.nbytes():
        return None
    backing = min_tile.as_strided(
        (n_slots, *first.shape),
        (tile_numel, *first.stride()),
        storage_offset=min_tile.storage_offset(),
    )
    return backing, None if is_identity else tuple(slots)


def _output_kernel_candidate(
    value: torch.Tensor, gate: BitExactFusionGate, sig
) -> bool:
    return (
        value.is_cuda
        and value.dtype == torch.float32
        and not torch.is_grad_enabled()
        and gate.can_attempt(sig)
    )


def get_tile_parallel_state():
    if not dist.is_initialized() or not model_parallel_is_initialized():
        return 0, 1
    return get_decode_parallel_rank(), get_decode_parallel_world_size()


def tile_owners(
    num_tiles: int, world: int, light_rank: int | None = None, keep: int = 1
) -> list[int]:
    """Decode rank of every tile: round-robin, except that ``light_rank`` hands
    its last tiles to the other ranks, at most one each, keeping ``keep``."""
    owners = [index % world for index in range(num_tiles)]
    if light_rank is None or not 0 <= light_rank < world:
        return owners
    mine = [index for index, owner in enumerate(owners) if owner == light_rank]
    takers = sorted(
        (rank for rank in range(world) if rank != light_rank),
        key=lambda rank: (owners.count(rank), rank),
    )
    for index, rank in zip(reversed(mine[keep:]), takers):
        owners[index] = rank
    return owners


@dataclass
class TileGrid:
    """One tiled decode's latent tiles (row-major) and assembly layout."""

    tiles: list[torch.Tensor]
    rows: int
    cols: int
    y_overlap: list[int]
    x_overlap: list[int]


class TileDecodeSchedule:
    """Decodes the tiles of the VAE's tiled decodes over the decode group.

    The default schedules one temporal window at a time: each window's tiles
    are dealt over the group (``_decode_tile_owners``, light-rank hand-off
    included) and gathered before the next window starts.
    """

    def begin(self, vae, grids: list[TileGrid]) -> None:
        """Every window grid of one ``decode_temporal`` call, in decode
        order, before the first window decodes. The default does nothing."""

    def decode(self, vae, grid: TileGrid, window: int | None) -> list[torch.Tensor]:
        """Every decoded tile of ``grid``, in grid order. ``window`` is the
        grid's window index in the running ``decode_temporal`` call, or
        ``None`` outside one."""
        return vae._decode_tiles_per_window(grid)

    def end(self, vae) -> None:
        """After the call's last window, also when the decode raises."""


@dataclass
class _CrossWindowRun:
    start_window: int
    end_window: int
    expected_window: int
    tile_key: tuple[tuple[int, ...], torch.dtype, torch.device]
    grid_sizes: list[int]
    units: list[torch.Tensor | None]
    cursor: int = 0
    buffer: deque[torch.Tensor] = field(default_factory=deque)
    decoded_spec: tuple[tuple[int, ...], torch.dtype] | None = None


class CrossWindowTileDecodeSchedule(TileDecodeSchedule):
    """Schedule equal-shaped tiles across adjacent temporal windows.

    When a window's tile count is not divisible by the decode group size
    (for example 28 tiles per window on 8 ranks), per-window scheduling
    leaves the same ranks one tile short on every window. This schedule
    flattens contiguous runs of equal-shaped window grids and decodes them
    in balanced waves of multiples of ``tile_world_size``, buffering at most
    ``tile_world_size - 1`` pre-decoded tiles for the next window while
    preserving window assembly order, ``on_frames`` streaming, and
    light-rank audio overlap hand-off.
    """

    def __init__(self) -> None:
        self._runs: dict[int, _CrossWindowRun] = {}
        self._tile_rank: int = 0
        self._tile_world_size: int = 1

    @staticmethod
    def _uniform_grid_key(
        grid: TileGrid,
    ) -> tuple[tuple[int, ...], torch.dtype, torch.device] | None:
        if not grid.tiles:
            return None
        first = grid.tiles[0]
        key = (tuple(first.shape), first.dtype, first.device)
        for tile in grid.tiles[1:]:
            if (tuple(tile.shape), tile.dtype, tile.device) != key:
                return None
        return key

    def begin(self, vae, grids: list[TileGrid]) -> None:
        self.end(vae)
        if not getattr(vae, "parallel_tiling", False) or getattr(
            vae, "training", False
        ):
            return
        tile_rank, tile_world_size = get_tile_parallel_state()
        if tile_world_size <= 1:
            return
        _, window_batch = vae._batch_caps()
        if window_batch != 1:
            return

        self._tile_rank = tile_rank
        self._tile_world_size = tile_world_size

        n = len(grids)
        idx = 0
        while idx < n:
            key = self._uniform_grid_key(grids[idx])
            if key is None:
                idx += 1
                continue
            stop = idx + 1
            while stop < n and self._uniform_grid_key(grids[stop]) == key:
                stop += 1

            run_grids = grids[idx:stop]
            run_sizes = [len(g.tiles) for g in run_grids]
            total_units = sum(run_sizes)
            if (
                stop - idx >= 2
                and total_units >= tile_world_size
                and any(size % tile_world_size != 0 for size in run_sizes)
            ):
                units: list[torch.Tensor | None] = [
                    tile for g in run_grids for tile in g.tiles
                ]
                run = _CrossWindowRun(
                    start_window=idx,
                    end_window=stop,
                    expected_window=idx,
                    tile_key=key,
                    grid_sizes=run_sizes,
                    units=units,
                )
                for w in range(idx, stop):
                    self._runs[w] = run
            idx = stop

    def decode(self, vae, grid: TileGrid, window: int | None) -> list[torch.Tensor]:
        if window is None:
            return vae._decode_tiles_per_window(grid)
        run = self._runs.get(window)
        if run is None:
            return vae._decode_tiles_per_window(grid)
        expected_size = run.grid_sizes[window - run.start_window]
        if (
            window != run.expected_window
            or len(grid.tiles) != expected_size
            or self._uniform_grid_key(grid) != run.tile_key
        ):
            self._drop_run(run)
            return vae._decode_tiles_per_window(grid)

        run.expected_window += 1
        grid_len = len(grid.tiles)
        need = grid_len - len(run.buffer)
        if need > 0:
            world = self._tile_world_size
            remaining = len(run.units) - run.cursor
            if vae.light_tile_budget > 0:
                wave_len = need
            else:
                wave_len = min(remaining, ((need + world - 1) // world) * world)
            wave_tiles = run.units[run.cursor : run.cursor + wave_len]
            for i in range(run.cursor, run.cursor + wave_len):
                run.units[i] = None
            run.cursor += wave_len

            owners = vae._decode_tile_owners(wave_len, world)
            tile_batch, _ = vae._batch_caps()
            if vae.training and vae.decoder.mask_enabled:
                tile_batch = 1
            decoded_tasks = vae._run_tile_tasks(
                wave_tiles,
                vae._local_tile_indices(owners, self._tile_rank),
                vae.decode,
                tile_batch=tile_batch,
            )
            if run.decoded_spec is not None:
                spec_shape, spec_dtype = run.decoded_spec
                template_ref = wave_tiles[0]

                def like():
                    return template_ref.new_empty(spec_shape, dtype=spec_dtype)

            else:
                like = functools.partial(vae._decoded_tile_like, wave_tiles[0])

            wave_decoded = vae._all_gather_tiled_results(decoded_tasks, owners, like)
            if run.decoded_spec is None and wave_decoded:
                run.decoded_spec = (
                    tuple(wave_decoded[0].shape),
                    wave_decoded[0].dtype,
                )
            run.buffer.extend(wave_decoded)

        result = [run.buffer.popleft() for _ in range(grid_len)]
        if run.expected_window == run.end_window:
            self._drop_run(run)
        elif run.buffer:
            # Copy carry-over tiles out of the full all-gather allocation so
            # the consumed wave's buffer can be released before the next wave.
            run.buffer = deque(tile.clone() for tile in run.buffer)
        return result

    def _drop_run(self, run: _CrossWindowRun) -> None:
        for w in range(run.start_window, run.end_window):
            if self._runs.get(w) is run:
                del self._runs[w]
        run.units.clear()
        run.buffer.clear()

    def end(self, vae) -> None:
        for run in list(self._runs.values()):
            run.units.clear()
            run.buffer.clear()
        self._runs.clear()


class DiagonalGaussianDistribution(object):
    def __init__(self, parameters, upcast_fp32=True):
        if upcast_fp32:
            parameters = parameters.to(dtype=torch.float32)

        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = self.logvar.mul(0.5).exp_()

    @torch.compiler.disable
    def sample(self, generator=None):
        # No generator: the process-global CPU RNG (video keyframe encoding
        # samples under a scoped, seeded fork of it). With one, draw on the
        # generator's device.
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=None if generator is None else generator.device,
        )
        noise = noise.to(device=self.parameters.device)
        return noise.mul_(self.std).add_(self.mean)


class ClsTokenAggregator:
    def __init__(self, vae_model):
        self.vae = vae_model
        self.cls_tokens = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cls_tokens and hasattr(self.vae.encoder, "loss_info"):
            self.vae.encoder.loss_info["cls_token"] = torch.stack(
                self.cls_tokens, dim=0
            ).mean(dim=0)
        return False

    def collect(self):
        if (
            hasattr(self.vae.encoder, "loss_info")
            and "cls_token" in self.vae.encoder.loss_info
        ):
            self.cls_tokens.append(self.vae.encoder.loss_info["cls_token"].clone())


class AutoencoderKL(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    r"""
    Abstract shared base for the MiniMax H3 visual VAE.

    This class only carries the shared inference machinery (temporal
    chunking, tiling, encode/decode entry points). Instantiate the concrete
    subclass ``AutoencoderKLLegacy`` via ``from_pretrained`` instead.
    """

    _compilable_modules = ["encoder", "decoder"]
    _deprecated_kwargs = [
        "clip_length",
        "token_drop",
        "isolated_first_frame",
        "isolated_last_frame",
        "isolated_key_frame",
        "encoder_tiling",
        "decoder_tiling",
        "parallel_tiling",
        "decoder_tile_batch",
        "window_batch",
        "tile_size",
        "tile_overlap_min",
        "decoder_tile_size",
        "decoder_tile_overlap_min",
        "latent_patch_size",
        "crop_mode",
        "encoder_parallel",
        "decoder_parallel",
        "chunk_dim",
    ]  # legacy config keys accepted by from_pretrained for checkpoint compatibility
    # Set by minimax_h3_vae_cuda_opt at load and enabled per request by the
    # decode stage from the quality tier; None keeps one tile and one window
    # per decoder forward.
    _sgl_gate: VaeFastPathGate | None = None
    # A backend may assign its own per instance (e.g. in Platform.optimize_vae).
    decode_schedule: TileDecodeSchedule = TileDecodeSchedule()
    # Decode rank still busy with other work (the audio decode) when the tiled
    # decodes start, how many of its tiles they still hand to the others, and
    # how many each tiled decode leaves it until that budget is spent.
    light_tile_rank: int | None = None
    light_tile_budget: int = 0
    light_tile_keep: int = 1

    def setup_forward(self, **kwargs):
        self.clip_length = kwargs.get("clip_length", 17)
        self.token_drop = kwargs.get("token_drop", 0)
        self.frame_drop = self.token_drop * self.vae_ratio_t
        self.frame_pre_padding = (-self.clip_length) % self.vae_ratio_t
        self.tokens_chunk_size = math.ceil(self.clip_length / self.vae_ratio_t)
        self.token_overlap = (-self.token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(
            self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0
        )
        self.isolated_first_frame = kwargs.get("isolated_first_frame", False)
        self.isolated_last_frame = kwargs.get("isolated_last_frame", False)
        self.isolated_key_frame = kwargs.get("isolated_key_frame", False)

        self.encoder_tiling = kwargs.get("encoder_tiling", False)
        self.decoder_tiling = kwargs.get("decoder_tiling", False)
        # Decoder tiles and temporal windows per forward while the decode gate
        # is on (see MiniMaxH3VideoVAEConfig); 0 means all, 1 is the reference.
        self.decoder_tile_batch = kwargs.get("decoder_tile_batch", 1)
        self.window_batch = kwargs.get("window_batch", 1)
        self.tile_size = kwargs.get("tile_size", 256)
        self.tile_overlap_min = kwargs.get("tile_overlap_min", 64)
        self.decoder_tile_size = kwargs.get("decoder_tile_size", self.tile_size)
        self.decoder_tile_overlap_min = kwargs.get(
            "decoder_tile_overlap_min", self.tile_overlap_min
        )
        self._blend_weight_cache = {}
        # (latent tile shape, dtype, autocast dtype) -> decoded tile (shape, dtype)
        self._decoded_tile_specs = {}
        if "decode_schedule" not in self.__dict__:
            self.decode_schedule = CrossWindowTileDecodeSchedule()
        self.latent_patch_size = kwargs.get("latent_patch_size", 1)
        self.crop_mode = kwargs.get("crop_mode", "top_left")
        self.pixel_norm_type = kwargs.get("pixel_norm_type", "imagenet")

        if kwargs.get("encoder_parallel", False) or kwargs.get(
            "decoder_parallel", False
        ):
            raise ValueError(
                "MiniMax H3 VAE spatial sharding is unsupported; use complete-tile "
                "parallel decode instead"
            )
        parallel_tiling = kwargs.get("parallel_tiling", False)
        if hasattr(self, "parallel_tiling") and parallel_tiling != self.parallel_tiling:
            logger.warning(
                "Do not support changing parallel tiling after initialization"
            )
        else:
            self.parallel_tiling = parallel_tiling

        processor_kwargs = {
            "vae_ratio": self.vae_ratio,
            "vae_ratio_t": self.vae_ratio_t,
            "clip_length": self.clip_length,
            "frame_overlap": self.frame_overlap,
            "token_overlap": self.token_overlap,
            "tokens_chunk_size": self.tokens_chunk_size,
            "isolated_last_frame": self.isolated_last_frame,
            "latent_patch_size": self.latent_patch_size,
            "crop_mode": self.crop_mode,
            "pixel_norm_type": self.pixel_norm_type,
            "transform": self.transform,
            "transform_rev": self.transform_rev,
            "transform_rev_inplace": self.transform_rev_inplace,
            "use_3d_conv": self.use_3d_conv,
        }
        if hasattr(self, "processor"):
            for key, value in processor_kwargs.items():
                setattr(self.processor, key, value)
        else:
            self.processor = VAEProcessor(**processor_kwargs)

    def split_tiles(self, input_len, is_decoder=False):
        tile_size = self.decoder_tile_size if is_decoder else self.tile_size
        tile_overlap_min = (
            self.decoder_tile_overlap_min if is_decoder else self.tile_overlap_min
        )

        if tile_size >= input_len:
            return [0], [input_len], []

        N = math.ceil(input_len / tile_size)
        while True:
            overlaps = [tile_overlap_min] * (N - 1)
            remaining = tile_size * N - sum(overlaps) - input_len

            if remaining < 0:
                N += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (N - 1)] += self.vae_ratio

        tile_start_idx = [0]
        for i in range(N - 1):
            tile_start_idx.append(tile_start_idx[-1] + tile_size - overlaps[i])

        tile_len = [tile_size] * N
        return tile_start_idx, tile_len, overlaps

    def blend(
        self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int
    ) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)

        cache_key = (blend_extent, b.device, b.dtype)
        weights = self._blend_weight_cache.get(cache_key)
        if weights is None:
            positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
            weights = (1 - positions / blend_extent, positions / blend_extent)
            self._blend_weight_cache[cache_key] = weights
        weight_a, weight_b = weights

        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = weight_a.view(shape)
        weight_b = weight_b.view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        a_overlap = a[tuple(slice_a)]

        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        b_overlap = b[tuple(slice_b)]

        blended = a_overlap * weight_a
        blended.add_(b_overlap * weight_b)

        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            b_rest = b[tuple(slice_b_rest)]
            return torch.cat([blended, b_rest], dim=dim)
        else:
            return blended

    def _batch_caps(self) -> tuple[int, int]:
        # (tiles, windows) per decoder forward; the caps apply only under the gate.
        if self._sgl_gate is not None and self._sgl_gate.enabled:
            return self.decoder_tile_batch, self.window_batch
        return 1, 1

    def _assemble_tiles(self, rows, y_overlap, x_overlap):
        if _TILE_ASSEMBLE_FUSION.disabled:
            return self._assemble_tiles_eager(rows, y_overlap, x_overlap)
        flat = [tile for row in rows for tile in row]
        first = flat[0]
        if not (
            first.is_cuda
            and first.dtype == torch.float32
            and not torch.is_grad_enabled()
            and all(
                tile.shape == first.shape
                and tile.dtype == first.dtype
                and tile.device == first.device
                for tile in flat[1:]
            )
        ):
            return self._assemble_tiles_eager(rows, y_overlap, x_overlap)
        shared = _shared_tiles_view(flat)
        if shared is None:
            # Distinct tile allocations (e.g. single-GPU memory mode or exact
            # quality with decoder_tile_batch=1) would require a full-window
            # FP32 torch.stack (~588 MiB at 1344x768). Keep CUDA on eager; only
            # ROCm materializes the stack, and only after the gate accepts.
            if not current_platform.is_rocm():
                return self._assemble_tiles_eager(rows, y_overlap, x_overlap)
            tiles, tile_order = None, None
        else:
            tiles, tile_order = shared
        base_sig = (
            tuple(first.shape),
            len(rows),
            len(rows[0]),
            tuple(y_overlap),
            tuple(x_overlap),
        )
        sig = (*base_sig, tile_order is not None)
        if not _output_kernel_candidate(first, _TILE_ASSEMBLE_FUSION, sig):
            return self._assemble_tiles_eager(rows, y_overlap, x_overlap)

        def run_fused():
            if tiles is not None:
                backing = tiles
            else:
                try:
                    backing = torch.stack(flat)
                except (torch.OutOfMemoryError, MemoryError) as exc:
                    raise _TileStackOOMError from exc
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        raise _TileStackOOMError from exc
                    raise
            return h3_vae_assemble_tiles(
                backing,
                len(rows),
                len(rows[0]),
                base_sig[3],
                base_sig[4],
                tile_order=tile_order,
            )

        try:
            return _TILE_ASSEMBLE_FUSION.run(
                run_fused,
                lambda: self._assemble_tiles_eager(rows, y_overlap, x_overlap),
                sig=sig,
                logger=logger,
                reraise=(_TileStackOOMError,),
            )
        except _TileStackOOMError:
            return self._assemble_tiles_eager(rows, y_overlap, x_overlap)

    def _assemble_tiles_eager(self, rows, y_overlap, x_overlap):
        output_height = sum(
            row[0].shape[-2] - (y_overlap[i] if i < len(rows) - 1 else 0)
            for i, row in enumerate(rows)
        )
        output_width = sum(
            tile.shape[-1] - (x_overlap[j] if j < len(rows[0]) - 1 else 0)
            for j, tile in enumerate(rows[0])
        )
        output = rows[0][0].new_empty(
            (*rows[0][0].shape[:-2], output_height, output_width)
        )

        y_offset = 0
        # released VAE blends vertically before horizontally; preserve that
        # order while writing each cropped tile into the final tensor
        for i, row in enumerate(rows):
            row_height = row[0].shape[-2] - (y_overlap[i] if i < len(rows) - 1 else 0)
            x_offset = 0
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(rows[i - 1][j], tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, x_overlap[j - 1], dim=-1)
                if i < len(rows) - 1:
                    tile = tile[..., : -y_overlap[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, : -x_overlap[j]]

                tile_height, tile_width = tile.shape[-2:]
                output[
                    ...,
                    y_offset : y_offset + tile_height,
                    x_offset : x_offset + tile_width,
                ].copy_(tile)
                x_offset += tile_width
            y_offset += row_height

        return output

    def _decoded_tile_like(self, tile):
        """An empty decoded ``tile``, for a rank that decodes no tile of a tiled
        decode but still joins its all-gather; the first one of each latent
        tile shape decodes the tile to learn the output's."""
        device_type = tile.device.type
        autocast_dtype = (
            torch.get_autocast_dtype(device_type)
            if device_type in ("cuda", "npu") and torch.is_autocast_enabled(device_type)
            else False
        )
        key = (
            tuple(tile.shape),
            tile.dtype,
            autocast_dtype,
        )
        spec = self._decoded_tile_specs.get(key)
        if spec is None:
            decoded = self.decode(tile)
            spec = self._decoded_tile_specs[key] = (tuple(decoded.shape), decoded.dtype)
        return tile.new_empty(spec[0], dtype=spec[1])

    def _all_gather_tiled_results(self, tasks, owners, like=None):
        """Every tile's decode, gathered from its owner. ``like()`` gives an
        empty decoded tile for a rank that owns none (``_decoded_tile_like``)."""
        tile_rank, tile_world_size = get_tile_parallel_state()

        if not tasks and like is None:
            raise ValueError(f"Found empty tasks on tile rank {tile_rank}")

        counts = [owners.count(rank) for rank in range(tile_world_size)]
        if len(tasks) != counts[tile_rank]:
            raise ValueError(
                f"Expected {counts[tile_rank]} tiled tasks on rank {tile_rank}, "
                f"got {len(tasks)} for num_tiles={len(owners)}, "
                f"world_size={tile_world_size}"
            )

        max_tasks = max(counts)
        if not tasks:
            template = like()
            stacked = template.new_zeros((max_tasks, *template.shape))
        elif len(tasks) == max_tasks:
            stacked = torch.stack(tasks, dim=0)
        else:
            stacked = tasks[0].new_empty((max_tasks, *tasks[0].shape))
            torch.stack(tasks, dim=0, out=stacked[: len(tasks)])
            stacked[len(tasks) :].zero_()

        # Every rank derives the same ownership, so every rank's task count is
        # known. Pad only the leading task dimension and use a single
        # equal-shape all-gather; the previous path paid for a barrier, a shape
        # all-gather, and then a padded data all-gather per temporal clip.
        gathered = get_decode_parallel_group_coordinator().all_gather(
            stacked, separate_tensors=True
        )

        taken = [0] * tile_world_size
        results = []
        for owner in owners:
            results.append(gathered[owner][taken[owner]])
            taken[owner] += 1
        return results

    def _local_tile_indices(self, owners, tile_rank):
        return [index for index, owner in enumerate(owners) if owner == tile_rank]

    def _decode_tile_owners(self, num_tiles, tile_world_size):
        """Tile owners of a tiled decode; while ``light_tile_budget`` lasts it
        lightens ``light_tile_rank`` and spends the tiles handed off (at least one)."""
        if self.light_tile_budget <= 0:
            return tile_owners(num_tiles, tile_world_size)
        owners = tile_owners(
            num_tiles, tile_world_size, self.light_tile_rank, self.light_tile_keep
        )
        handed = tile_owners(num_tiles, tile_world_size).count(
            self.light_tile_rank
        ) - owners.count(self.light_tile_rank)
        self.light_tile_budget -= max(1, handed)
        return owners

    def _run_tile_tasks(
        self, tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch: int = 1
    ):
        # tile_batch complete tiles per call, in order; 0 = all, 1 = the released recipe.
        local = [tiles[index] for index in tile_indices]
        if not local:
            return []
        capacity = (tile_batch or len(local)) * int(local[0].shape[0])
        return forward_many(
            local, forward=forward_fn, capacity=capacity, collector=cls_agg
        )

    def tiled_encode(self, x):
        if self.parallel_tiling:  # Fast online encoding for large videos
            tile_rank, tile_world_size = get_tile_parallel_state()
        else:
            tile_rank, tile_world_size = 0, 1

        height, width = x.shape[-2], x.shape[-1]
        y_idx, y_len, y_overlap = self.split_tiles(height, False)
        x_idx, x_len, x_overlap = self.split_tiles(width, False)

        i_max, j_max = len(y_idx), len(x_idx)
        num_tiles = i_max * j_max
        if tile_world_size > num_tiles:
            # Every rank executes this replicated path. When the canvas has
            # fewer tiles than ranks, run locally instead of assigning
            # empty task lists that cannot participate in the tensor gather.
            tile_rank, tile_world_size = 0, 1

        x_tiles = []
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            for j, (j_pos, j_len) in enumerate(zip(x_idx, x_len)):
                tile = x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                x_tiles.append(tile)

        with ClsTokenAggregator(self) as agg:
            owners = tile_owners(num_tiles, tile_world_size)
            encoded_tasks = self._run_tile_tasks(
                x_tiles, self._local_tile_indices(owners, tile_rank), self.encode, agg
            )

            if tile_world_size > 1:
                all_encoded = self._all_gather_tiled_results(encoded_tasks, owners)
                if agg.cls_tokens:
                    agg.cls_tokens = self._all_gather_tiled_results(
                        agg.cls_tokens, owners
                    )
            else:
                all_encoded = encoded_tasks

        rows = [[None for _ in range(j_max)] for _ in range(i_max)]
        for idx, encoded in enumerate(all_encoded):
            i, j = idx // j_max, idx % j_max
            rows[i][j] = encoded.to(x.device)

        latent_y_overlap = [
            tile_overlap // self.vae_ratio for tile_overlap in y_overlap
        ]
        latent_x_overlap = [
            tile_overlap // self.vae_ratio for tile_overlap in x_overlap
        ]

        z = self._assemble_tiles(rows, latent_y_overlap, latent_x_overlap)

        return z

    def decode_tile_grid(self, z) -> TileGrid:
        """Split a latent clip into row-major decoder tiles and assembly layout."""
        height, width = (
            z.shape[-2] * self.vae_ratio,
            z.shape[-1] * self.vae_ratio,
        )
        y_idx, y_len, y_overlap = self.split_tiles(height, True)
        x_idx, x_len, x_overlap = self.split_tiles(width, True)

        z_tiles = []
        for i_pos, i_len in zip(y_idx, y_len):
            i_pos, i_len = (
                i_pos // self.vae_ratio,
                i_len // self.vae_ratio,
            )
            for j_pos, j_len in zip(x_idx, x_len):
                j_pos, j_len = (j_pos // self.vae_ratio, j_len // self.vae_ratio)
                tile = z[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                z_tiles.append(tile)

        return TileGrid(
            tiles=z_tiles,
            rows=len(y_idx),
            cols=len(x_idx),
            y_overlap=y_overlap,
            x_overlap=x_overlap,
        )

    def _decode_tiles_per_window(self, grid: TileGrid) -> list[torch.Tensor]:
        if self.parallel_tiling:  # Fast online decoding for large videos
            tile_rank, tile_world_size = get_tile_parallel_state()
        else:
            tile_rank, tile_world_size = 0, 1

        z_tiles = grid.tiles
        num_tiles = len(z_tiles)
        if tile_world_size > num_tiles:
            # See tiled_encode: small canvases fall back to replicated local
            # tiling so no decode rank is assigned an empty task list.
            tile_rank, tile_world_size = 0, 1

        owners = self._decode_tile_owners(num_tiles, tile_world_size)
        tile_batch, _ = self._batch_caps()
        if self.training and self.decoder.mask_enabled:
            tile_batch = 1
        decoded_tasks = self._run_tile_tasks(
            z_tiles,
            self._local_tile_indices(owners, tile_rank),
            self.decode,
            tile_batch=tile_batch,
        )

        if tile_world_size > 1:
            return self._all_gather_tiled_results(
                decoded_tasks,
                owners,
                functools.partial(self._decoded_tile_like, z_tiles[0]),
            )
        return decoded_tasks

    def tiled_decode(self, z, window: int | None = None):
        grid = self.decode_tile_grid(z)
        all_decoded = self.decode_schedule.decode(self, grid, window)

        j_max = grid.cols
        rows = [[None for _ in range(j_max)] for _ in range(grid.rows)]
        for idx, decoded in enumerate(all_decoded):
            i, j = idx // j_max, idx % j_max
            rows[i][j] = decoded.to(z.device)

        dec = self._assemble_tiles(rows, grid.y_overlap, grid.x_overlap)
        return dec

    def enable_tiling(self) -> None:
        """Turn on tiled decode for subsequent decodes.

        `decoder_tiling` is read per decode in `_adaptive_decode`, so setting
        it here takes effect on the next call. Models that already tile from
        their VAE config (MiniMax-H3) are unaffected; this exists so the
        runtime `--vae-tiling` switch reaches this VAE at all instead of
        raising into the caller's guard.
        """
        self.decoder_tiling = True

    def _adaptive_encode(self, x):
        if self.encoder_tiling:
            return self.tiled_encode(x)
        else:
            return self.encode(x)

    def _adaptive_decode(self, z, *, window: int | None = None):
        if self.decoder_tiling:
            return self.tiled_decode(z, window=window)
        else:
            return self.decode(z)

    def trim_code(self, z, target_codes):
        if target_codes < z.shape[2]:
            if self.causal_encoder:
                z = z[:, :, -target_codes:, :, :]
            else:
                start_frame = (z.shape[2] - target_codes) // 2
                z = z[:, :, start_frame : start_frame + target_codes, :, :]
        return z

    def trim_output(self, dec, target_frames):
        if target_frames < dec.shape[2]:
            if self.causal_encoder:  # This is defined by encoder, not decoder
                dec = dec[:, :, -target_frames:, :, :]
            else:
                start_frame = (dec.shape[2] - target_frames) // 2
                dec = dec[:, :, start_frame : start_frame + target_frames, :, :]
        return dec

    def encode_temporal(self, x):
        offset_frame = (
            1 if self.isolated_first_frame and self.frame_pre_padding == 0 else 0
        )

        frame_num = x.shape[2]
        pad_size = (offset_frame - frame_num) % self.clip_length
        padded_frame_num = frame_num + pad_size
        num_chunks = (padded_frame_num - offset_frame) // self.clip_length

        z_list = []
        for i in range(num_chunks):
            start_idx = i * self.clip_length + offset_frame
            end_idx = (i + 1) * self.clip_length + offset_frame
            clip_x = x[:, :, start_idx : min(end_idx, frame_num), :, :]
            if end_idx > frame_num:
                pad_frames = x[:, :, -1:].expand(-1, -1, end_idx - frame_num, -1, -1)
                clip_x = torch.cat([clip_x, pad_frames], dim=2)

            if self.isolated_key_frame:
                key_frame = clip_x[:, :, :1, :, :]
                z_key = self._adaptive_encode(key_frame)

                if clip_x.shape[2] > 1:
                    video_frames = clip_x[:, :, 1:, :, :]
                    z_video = self._adaptive_encode(video_frames)
                    z = torch.cat([z_key, z_video], dim=2)
                else:
                    z = z_key
            else:
                z = self._adaptive_encode(clip_x)

            z_list.append(z)

        z = torch.cat(z_list, dim=2)
        if self.token_drop > 0:
            z = z[:, :, : -self.token_drop]

        if self.isolated_first_frame:
            input_first_frame = x[:, :, :1, :, :]
            z_first_frame = self._adaptive_encode(input_first_frame)

            if self.frame_pre_padding == 0:
                z = torch.cat([z_first_frame, z], dim=2)
            else:
                z = torch.cat([z_first_frame, z[:, :, 1:, :, :]], dim=2)

        if self.isolated_last_frame:
            last_frame_idx = padded_frame_num - self.frame_drop + offset_frame
            if last_frame_idx >= frame_num:
                input_last_frame = x[:, :, -1:, :, :]
            else:
                input_last_frame = x[:, :, last_frame_idx : last_frame_idx + 1, :, :]
            z_last_frame = self._adaptive_encode(input_last_frame)
            z = torch.cat([z, z_last_frame], dim=2)

        return z

    def _decode_temporal_pad_frames(self, z, pad_tokens):
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.vae_ratio_t
        if intra_tail == 0:
            return int(pad_tokens) * int(self.vae_ratio_t)

        z_len_before_pad = z.shape[2] - pad_tokens
        return sum(
            (
                intra_tail
                if (z_len_before_pad + k) % self.tokens_chunk_size == 0
                else self.vae_ratio_t
            )
            for k in range(pad_tokens)
        )

    def _decode_temporal_output_frame_plan(
        self, z, z_head, z_tail, num_chunks, pad_tokens
    ):
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap_frames = 0

        if z_head is not None:
            total_frames += 1

        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_token_len = max(
                0, min(t_end_idx, z.shape[2]) - min(t_start_idx, z.shape[2])
            )
            if i == 0 and z_head is not None:
                clip_token_len += z_head.shape[2]
            if i == num_chunks - 1 and z_tail is not None:
                clip_token_len += z_tail.shape[2]

            clip_frame_len = clip_token_len * self.vae_ratio_t
            if i == 0 and z_head is not None:
                clip_frame_len = max(0, clip_frame_len - self.vae_ratio_t)
            if i == num_chunks - 1 and z_tail is not None:
                clip_frame_len = max(0, clip_frame_len - self.vae_ratio_t)

            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_frame_len)
                chunk_frames = max(0, f_end_idx - f_start_idx - self.frame_pre_padding)
                if j == 0:
                    total_frames += chunk_frames
                else:
                    final_overlap_frames = chunk_frames

        total_frames += final_overlap_frames
        if z_tail is not None:
            total_frames += 1

        pad_frames = self._decode_temporal_pad_frames(z, pad_tokens)
        return int(total_frames), int(pad_frames), int(total_frames - pad_frames)

    def _iter_decoded_windows(self, z, head, tail, count):
        _, window_batch = self._batch_caps()
        return decode_windows(
            self, z, head=head, tail=tail, count=count, window_limit=window_batch
        )

    def _blended_frames(self, part, overlap):
        if overlap is None:
            return part
        return self.blend(overlap, part, self.frame_overlap, dim=-3)

    def _write_frames(self, dec, part, overlap, *, start: int, count: int) -> None:
        sig = overlap is not None
        if _output_kernel_candidate(
            part, _TEMPORAL_BLEND_FUSION, sig
        ) and can_use_minimax_h3_vae_temporal_blend_write(
            part,
            overlap,
            blend_extent=self.frame_overlap,
            out=dec,
            start=start,
            count=count,
        ):
            reference = None
            if not _TEMPORAL_BLEND_FUSION.is_verified(sig):
                reference = self._blended_frames(part, overlap)[:, :, :count]
            minimax_h3_vae_temporal_blend_write(
                part,
                overlap,
                blend_extent=self.frame_overlap,
                out=dec,
                start=start,
                count=count,
            )
            if reference is not None:
                written = dec[:, :, start : start + count]
                verdict = _TEMPORAL_BLEND_FUSION.accept_or_fallback(
                    written, reference, sig=sig, logger=logger
                )
                if verdict is not written:
                    written.copy_(reference)
            return
        dec[:, :, start : start + count].copy_(
            self._blended_frames(part, overlap)[:, :, :count]
        )

    def _decode_temporal_streaming(
        self, z, z_head, z_tail, num_chunks, pad_tokens, on_frames
    ):
        total_frames, pad_frames, output_frames = (
            self._decode_temporal_output_frame_plan(
                z, z_head, z_tail, num_chunks, pad_tokens
            )
        )
        if output_frames <= 0:
            raise ValueError(
                f"decode_temporal streaming planned non-positive output_frames={output_frames} "
                f"total_frames={total_frames} pad_frames={pad_frames}"
            )

        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        dec = None
        dec_overlap = None
        write_pos = 0
        logical_frames = 0
        dropped_frames = 0
        decoded_count = 0

        def write_part(part, overlap=None):
            nonlocal dec, write_pos, logical_frames, dropped_frames
            part_frames = int(part.shape[2])
            if part_frames <= 0:
                return
            logical_frames += part_frames
            if dec is None:
                out_shape = list(part.shape)
                out_shape[2] = output_frames
                dec = torch.empty(out_shape, dtype=part.dtype, device=part.device)

            remaining = int(dec.shape[2]) - write_pos
            copy_frames = min(part_frames, max(0, remaining))
            if copy_frames > 0:
                self._write_frames(
                    dec, part, overlap, start=write_pos, count=copy_frames
                )
                write_pos += copy_frames
                if on_frames is not None:
                    on_frames(dec[:, :, write_pos - copy_frames : write_pos])
            dropped_frames += part_frames - copy_frames

        for i, clip_dec in self._iter_decoded_windows(z, z_head, z_tail, num_chunks):
            decoded_count += 1
            if clip_dec.device != z.device:
                clip_dec = clip_dec.to(z.device)

            dec_tail = None
            if i == 0 and z_head is not None:
                write_part(
                    clip_dec[:, :, self.vae_ratio_t - 1 : self.vae_ratio_t, :, :]
                )
                clip_dec = clip_dec[:, :, self.vae_ratio_t :, :, :]

            if i == num_chunks - 1 and z_tail is not None:
                dec_tail = clip_dec[:, :, -1:, :, :]
                clip_dec = clip_dec[:, :, : -self.vae_ratio_t, :, :]

            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, self.frame_pre_padding :, :, :]

                if j == 0:
                    write_part(clip_dec_chunk, dec_overlap)
                    dec_overlap = None
                else:
                    # Break the view's reference to the full decoded clip so earlier
                    # temporal chunks can be released before the final output exists.
                    dec_overlap = clip_dec_chunk.contiguous()

            if i == num_chunks - 1:
                if dec_overlap is not None:
                    write_part(dec_overlap)
                    dec_overlap = None
                if dec_tail is not None:
                    write_part(dec_tail)

            del clip_dec

        if dec is None:
            raise RuntimeError("decode_temporal streaming produced no output tensor")
        if (
            logical_frames != total_frames
            or dropped_frames != pad_frames
            or write_pos != output_frames
        ):
            raise RuntimeError(
                "decode_temporal streaming frame plan mismatch: "
                f"logical_frames={logical_frames} total_frames={total_frames} "
                f"dropped_frames={dropped_frames} pad_frames={pad_frames} "
                f"write_pos={write_pos} output_frames={output_frames}"
            )

        return dec

    def decode_temporal(self, z, on_frames=None):
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t

        isolated_token_num = 0
        if self.isolated_first_frame and self.frame_pre_padding == 0:
            isolated_token_num = isolated_token_num + 1
        if self.isolated_last_frame:
            isolated_token_num = isolated_token_num + 1

        pseudo_total_tokens = z.shape[2] - isolated_token_num + self.token_drop

        pad_tokens = 0
        remainder = pseudo_total_tokens % self.tokens_chunk_size
        if remainder != 0:
            if self.training:
                raise ValueError(f"Temporal token length {z.shape[2]} is wrong!")
            else:
                pad_tokens = self.tokens_chunk_size - remainder
                pseudo_total_tokens = pseudo_total_tokens + pad_tokens

        pseudo_num_chunks = pseudo_total_tokens // self.tokens_chunk_size
        num_chunks = pseudo_num_chunks - int(self.token_drop > 0)

        z_head = None
        if self.isolated_first_frame and self.frame_pre_padding == 0:
            z_head = z[:, :, :1, :, :]
            z = z[:, :, 1:, :, :]

        z_tail = None
        if self.isolated_last_frame:
            z_tail = z[:, :, -1:, :, :]
            z = z[:, :, :-1, :, :]

        if pad_tokens > 0:
            pad_z = z[:, :, -1:, :, :].expand(-1, -1, pad_tokens, -1, -1)
            z = torch.cat([z, pad_z], dim=2)

        if not self.training and envs.MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT:
            return self._decode_temporal_streaming(
                z, z_head, z_tail, num_chunks, pad_tokens, on_frames
            )

        decoded_tasks = []
        for i, clip_dec in self._iter_decoded_windows(z, z_head, z_tail, num_chunks):
            decoded_tasks.append((i, clip_dec))

        clip_dec_list = [clip_dec.to(z.device) for _, clip_dec in decoded_tasks]

        dec_list = []
        dec_overlap = None

        dec_head = None
        if z_head is not None:
            dec_head = clip_dec_list[0][
                :, :, self.vae_ratio_t - 1 : self.vae_ratio_t, :, :
            ]
            clip_dec_list[0] = clip_dec_list[0][:, :, self.vae_ratio_t :, :, :]

        dec_tail = None
        if z_tail is not None:
            dec_tail = clip_dec_list[-1][:, :, -1:, :, :]
            clip_dec_list[-1] = clip_dec_list[-1][:, :, : -self.vae_ratio_t, :, :]

        if dec_head is not None:
            dec_list.append(dec_head)

        for i in range(num_chunks):
            for j in range(int(self.token_drop > 0) + 1):
                clip_dec = clip_dec_list[i]

                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, self.frame_pre_padding :, :, :]

                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = self.blend(
                            dec_overlap, clip_dec_chunk, self.frame_overlap, dim=-3
                        )
                    dec_list.append(clip_dec_chunk)
                else:
                    dec_overlap = clip_dec_chunk

        if dec_overlap is not None:
            dec_list.append(dec_overlap)

        if dec_tail is not None:
            dec_list.append(dec_tail)

        dec = torch.cat(dec_list, dim=2)

        pad_frames = self._decode_temporal_pad_frames(z, pad_tokens)
        if pad_frames > 0:
            dec = dec[:, :, :-pad_frames, :, :]

        if on_frames is not None:
            on_frames(dec)
        return dec

    def decode_base(self, z, frame_num=None, process_image=False, on_frames=None):
        """``on_frames`` receives every output frame once, in order, as soon as it is final."""
        if on_frames is not None and (
            process_image or not self.use_3d_conv or frame_num is not None
        ):
            raise ValueError("on_frames needs an untrimmed temporal video decode")
        if process_image or not self.use_3d_conv:
            if not self.use_3d_conv and z.ndim == 5:
                z = z.squeeze(2)

            recon = self._adaptive_decode(z)
        else:
            recon = self.decode_temporal(z, on_frames=on_frames)

        if self.use_3d_conv:
            if frame_num is not None:
                target_frames = frame_num
            else:
                target_frames = recon.shape[2]

            recon = self.trim_output(recon, target_frames)
            if process_image:
                recon = recon.squeeze(2)

        return recon

    #########################################################
    # following methods are for inference
    #########################################################

    @torch.no_grad()
    def encode_images(
        self,
        images: Union[List[np.ndarray], List[torch.Tensor]],
        transform_input: bool = False,
        use_fp16_latent: bool = False,
        verbose: bool = False,
        generator: Union[torch.Generator, None] = None,
    ) -> List[torch.Tensor]:
        """encode images into latents

        Args:
            images (Union[List[np.ndarray], List[torch.Tensor]]):
                List of images, single input will be wrapped in a list.
                If input is a list of np.ndarray, it should be in shape B * (H, W, 3), dtype uint8.
                If input is a list of torch.Tensor, it should be in shape B * (3, H, W), dtype float32.
            transform_input (bool, optional):
                Whether to transform input using ImageNet std/mean. Defaults to False.
                If input is a list of np.ndarray, it will always be set to True.
            use_fp16_latent (bool, optional):
                Whether to use fp16 latent. Defaults to False.
            verbose (bool, optional):
                Whether to print debug information. Defaults to False.
            generator (torch.Generator, optional):
                RNG for the posterior sample. Defaults to the global CPU RNG.

        Returns:
            List[torch.Tensor]:
                List of image latents.
                If self.use_3d_conv is True, it should be in shape B * (D, 1, H', W').
                Otherwise, it should be in shape B * (D, H', W').
        """

        images = self.processor._ensure_list(images)
        runtime_owned = False

        if isinstance(images[0], Image.Image):
            images = [np.array(image) for image in images]

        if isinstance(images[0], np.ndarray):
            device = next(self.parameters()).device
            images = self.processor.convert_numpy_to_tensor(images, device)
            images = torch.split(images, 1, dim=0)
            transform_input = True
            runtime_owned = True

        if transform_input:
            images = [
                image.unsqueeze(0) if image.ndim == 3 else image for image in images
            ]
            images = [
                self.processor.transform_tensor(image, runtime_owned=runtime_owned)
                for image in images
            ]

        prepared = []
        for image_tensor in images:
            if image_tensor.ndim == 3:
                image_tensor = image_tensor.unsqueeze(0)
            _, _, h, w = image_tensor.shape
            new_h, new_w = self.processor._align_to_total_patch_size(h, w)
            image_tensor = self.processor._crop_to_align(image_tensor, new_h, new_w)
            prepared.append(image_tensor)

        if len(prepared) > 1 and len(set(t.shape for t in prepared)) == 1:
            stacked = torch.cat(prepared, dim=0)
            if verbose:
                logger.info(f"batch encode input shape {tuple(stacked.shape)}")
            all_latents = self.encode_base(stacked, True, generator=generator)
            image_latents = [
                all_latents[i].contiguous() for i in range(all_latents.shape[0])
            ]
        else:
            image_latents = []
            for image_tensor in prepared:
                if verbose:
                    logger.info(f"input shape {tuple(image_tensor.shape)}")
                image_latent = self.encode_base(image_tensor, True, generator=generator)
                image_latents.append(image_latent.squeeze(0).contiguous())

        if use_fp16_latent:
            image_latents = [lat.to(torch.float16) for lat in image_latents]

        if verbose:
            for lat in image_latents:
                logger.info(f"image latent shape {tuple(lat.shape)}")

        return image_latents

    @torch.no_grad()
    def encode_videos(
        self,
        videos: Union[List[np.ndarray], List[torch.Tensor]],
        transform_input: bool = False,
        use_fp16_latent: bool = False,
        verbose: bool = False,
        encode_prefix: bool = False,
    ) -> List[torch.Tensor]:
        """encode videos into latents

        Args:
            videos (Union[List[np.ndarray], List[torch.Tensor]]):
                List of videos, single input will be wrapped in a list.
                If input is a list of np.ndarray, it should be in shape B * (T, H, W, 3), dtype uint8.
                If input is a list of torch.Tensor, it should be in shape B * (3, T, H, W), dtype float32.
            transform_input (bool, optional):
                Whether to transform input using ImageNet std/mean. Defaults to False.
                If input is a list of np.ndarray, it will always be set to True.
            use_fp16_latent (bool, optional):
                Whether to use fp16 latent. Defaults to False.
            verbose (bool, optional):
                Whether to print debug information. Defaults to False.
            encode_prefix (bool, optional):
                Continuation (prefix) mode: prepend normalized
                black frames to token alignment, append black frames to chunk
                alignment, encode with token_drop disabled, then discard only
                the trailing padding tokens. Returns both latents and leading
                pad-frame counts. Defaults to False.

        Returns:
            List[torch.Tensor]:
                List of video latents, shape B * (D, T', H', W').
                With encode_prefix=True, returns
                (List[torch.Tensor], List[int]).
        """

        videos = self.processor._ensure_list(videos)
        runtime_owned = False

        if isinstance(videos[0], np.ndarray):
            device = next(self.parameters()).device
            videos = [
                self.processor.convert_numpy_to_tensor(video, device)
                for video in videos
            ]
            transform_input = True
            runtime_owned = True

        if transform_input:
            videos = [
                self.processor.transform_tensor(video, runtime_owned=runtime_owned)
                for video in videos
            ]
            videos = [video.transpose(0, 1) for video in videos]

        if encode_prefix:
            if self.isolated_last_frame:
                raise ValueError("encode_prefix does not support isolated_last_frame")

            video_latents = []
            prefix_pad_frames = []
            for video in videos:
                if video.ndim == 4:
                    video = video.unsqueeze(0)
                _, _, _, h, w = video.shape
                new_h, new_w = self.processor._align_to_total_patch_size(h, w)
                video = self.processor._crop_to_align(
                    video, new_h, new_w, is_video=True
                )

                model_alignment = (
                    self.token_drop,
                    self.frame_drop,
                    self.token_overlap,
                    self.frame_overlap,
                )
                processor_alignment = (
                    self.processor.token_overlap,
                    self.processor.frame_overlap,
                )
                self.token_drop = 0
                self.frame_drop = 0
                self.token_overlap = 0
                self.frame_overlap = 0
                self.processor.token_overlap = 0
                self.processor.frame_overlap = 0
                try:
                    orig_frames = video.shape[2]
                    leading, trailing, drop_tokens = (
                        self.processor.align_video_length_2pass(orig_frames)
                    )
                    _, _, _, cropped_h, cropped_w = video.shape
                    if leading > 0:
                        black = self.processor.transform(
                            video.new_zeros(leading, 3, cropped_h, cropped_w)
                        )
                        black = black.unsqueeze(0).permute(0, 2, 1, 3, 4)
                        video = torch.cat([black, video], dim=2)
                    if trailing > 0:
                        black = self.processor.transform(
                            video.new_zeros(trailing, 3, cropped_h, cropped_w)
                        )
                        black = black.unsqueeze(0).permute(0, 2, 1, 3, 4)
                        video = torch.cat([video, black], dim=2)

                    if verbose:
                        logger.info(
                            f"[encode_prefix] {orig_frames} frames -> "
                            f"pad leading={leading}, trailing={trailing} -> "
                            f"{video.shape[2]} frames"
                        )

                    video_latent = self.encode_base(video, False)
                    if drop_tokens > 0:
                        video_latent = video_latent[:, :, :-drop_tokens, :, :]
                    prefix_pad_frames.append(leading)
                finally:
                    (
                        self.token_drop,
                        self.frame_drop,
                        self.token_overlap,
                        self.frame_overlap,
                    ) = model_alignment
                    (
                        self.processor.token_overlap,
                        self.processor.frame_overlap,
                    ) = processor_alignment

                video_latents.append(video_latent.squeeze(0).contiguous())

            if use_fp16_latent:
                video_latents = [lat.to(torch.float16) for lat in video_latents]
            if verbose:
                for latent in video_latents:
                    logger.info(f"video latent shape {tuple(latent.shape)}")
            return video_latents, prefix_pad_frames

        prepared = []
        for video in videos:
            if video.ndim == 4:
                video = video.unsqueeze(0)
            used_frame_length = self.processor.get_suitable_video_length(
                video.shape[2], verbose
            )
            _, _, _, h, w = video.shape
            new_h, new_w = self.processor._align_to_total_patch_size(h, w)
            video = video[:, :, :used_frame_length, :, :]
            video = self.processor._crop_to_align(video, new_h, new_w, is_video=True)
            prepared.append(video)

        if len(prepared) > 1 and len(set(t.shape for t in prepared)) == 1:
            stacked = torch.cat(prepared, dim=0)
            if verbose:
                logger.info(f"batch encode input shape {tuple(stacked.shape)}")
            all_latents = self.encode_base(stacked, False)
            video_latents = [
                all_latents[i].contiguous() for i in range(all_latents.shape[0])
            ]
        else:
            video_latents = []
            for video in prepared:
                if verbose:
                    logger.info(f"input shape {tuple(video.shape)}")
                video_latent = self.encode_base(video, False)
                video_latents.append(video_latent.squeeze(0).contiguous())

        if use_fp16_latent:
            video_latents = [lat.to(torch.float16) for lat in video_latents]

        if verbose:
            for lat in video_latents:
                logger.info(f"video latent shape {tuple(lat.shape)}")

        return video_latents


# ============================================================================
# Legacy CNN VAE
# ============================================================================


class AutoencoderKLLegacy(AutoencoderKL):
    r"""
    A VAE model (legacy CNN-based) for encoding pixels into latents and decoding latent representations into pixels.
    """

    @register_to_config
    def __init__(
        self,
        in_channels=3,
        out_ch=3,
        ch=128,
        embed_dim=16,
        z_channels=16,
        use_3d_conv=False,
        # cnn vae
        zq_ch_encoder=None,
        zq_ch_decoder=None,
        num_res_blocks=2,
        num_res_blocks_decoder=None,
        ch_mult=[1, 2, 2, 4, 4, 8],
        space_down=[2, 2, 2, 2, 1, 1],
        space_up=[1, 2, 2, 2, 2, 1],
        time_down=None,
        time_up=None,
        padding_mode="zeros",
        padding_mode_t=None,
        use_t_isolated_gn=False,
        causal_encoder=True,
        causal_decoder=True,
        use_vit_decoder=False,
        vit_decoder_kwargs=None,
        # 2D image ViT decoder (Conv2d post_quant_conv) over one latent frame
        vit_decoder_2d=False,
        # stats
        shift_factor=0.0,
        scaling_factor=1.0,
        # pixel normalization
        pixel_norm_type="imagenet",
        load_encoder=True,
        # others
        **kwargs,
    ):
        ModelMixin.__init__(self)  # NOTE: avoid wrong @register_to_config

        if not use_3d_conv or not use_vit_decoder:
            raise NotImplementedError(
                "this release only supports use_3d_conv=True with use_vit_decoder=True"
            )

        self.transform = get_normalize_transform(pixel_norm_type)
        self.transform_rev = get_denormalize_transform(pixel_norm_type)
        self.transform_rev_inplace = get_denormalize_transform(
            pixel_norm_type, inplace=True
        )

        self.use_3d_conv = use_3d_conv
        self.causal_encoder = causal_encoder
        self.causal_decoder = causal_decoder

        # some registered parameters for simplicity
        self.vae_ratio = int(np.cumprod(space_down)[-1])
        self.vae_ratio_t = int(np.cumprod(time_down)[-1]) if time_down else 1
        self.config["vae_ratio"] = self.vae_ratio
        self.config["vae_ratio_t"] = self.vae_ratio_t

        # Configure inference-time chunking and tiling.
        self.setup_forward(**kwargs)

        # init encoder
        encoder_config = {
            "double_z": True,
            "z_channels": z_channels,
            "zq_ch": zq_ch_encoder,
            "in_channels": in_channels,
            "ch": ch,
            "num_res_blocks": num_res_blocks,
            "ch_mult": ch_mult,
            "space_down": space_down,
            "time_down": time_down,
            "padding_mode": padding_mode,
            "padding_mode_t": padding_mode_t,
            "causal": causal_encoder,
            "use_t_isolated_gn": use_t_isolated_gn,
        }
        self.encoder = EncoderFCN3D(**encoder_config) if load_encoder else None

        # init pointwise quant/post_quant conv
        self.quant_conv = (
            nn.Conv3d(z_channels * 2, 2 * embed_dim, 1) if load_encoder else None
        )
        post_quant_conv_cls = nn.Conv2d if vit_decoder_2d else nn.Conv3d
        self.post_quant_conv = post_quant_conv_cls(embed_dim, z_channels, 1)

        self.use_vit_decoder = use_vit_decoder
        self.vit_decoder_2d = vit_decoder_2d

        # init decoder
        vit_kwargs = {
            "patch_size": self.vae_ratio,
            "in_channels": z_channels,
            "out_channels": out_ch,
            **(vit_decoder_kwargs or {}),
        }
        if vit_decoder_2d:
            self.decoder = ViT2DDecoder(patch_size_t=1, t_causal=False, **vit_kwargs)
        else:
            vit_kwargs.setdefault("patch_size_t", self.vae_ratio_t)
            vit_kwargs.setdefault("t_causal", causal_decoder)
            self.decoder = ViT3DDecoder(**vit_kwargs)

    @torch.no_grad()
    @cached_vae_encode
    def encode(self, x):
        return self.quant_conv(self.encoder(x))

    @torch.no_grad()
    def decode(self, z):
        if self.vit_decoder_2d:
            # Tiling stays BC1HW; the image decoder consumes the single frame.
            return self.decoder(self.post_quant_conv(z.squeeze(2))).unsqueeze(2)
        z2 = self.post_quant_conv(z)
        if self.use_vit_decoder:
            return self.decoder(z2)
        return self.decoder(z2, z)

    def encode_base(self, input, process_image=False, generator=None):
        if self.use_3d_conv and input.ndim == 4:
            input = input.unsqueeze(2)

        if process_image or not self.use_3d_conv:
            moments = self._adaptive_encode(input)
        else:
            moments = self.encode_temporal(input)

        z = DiagonalGaussianDistribution(moments).sample(generator=generator)

        if process_image and self.use_3d_conv:
            z = self.trim_code(z, 1)

        return z
