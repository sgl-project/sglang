# SPDX-License-Identifier: Apache-2.0
"""Wan2.2 encoder and EMA LightVAE decoder used by Vidu S3."""

import copy
from collections import OrderedDict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.configs.models.vaes.base import (
    VAEConfig,
    is_spatial_shard_parallel_decode_mode,
)
from sglang.multimodal_gen.configs.models.vaes.vidu_s3 import ViduS3VAEArchConfig
from sglang.multimodal_gen.configs.models.vaes.wanvae import WanVAEConfig
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_call
from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import (
    load_vidu_s3_vae_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Graphs of the video encoder kept per codec, and the free memory a capture needs.
_ENCODE_GRAPHS = 4
_ENCODE_GRAPH_MIN_FREE = 16 << 30


class TileEncodeGraphs:
    """CUDA graphs of a single-frame tile encode, one set per tile shape.

    Each window re-encodes its last decoded frame as ~35 small tiles. The eager
    encoder is host-bound on them, and its deeper layers leave most SMs idle.
    Replays run the same kernels, so the latents are bit-identical. Tiles
    alternate between side streams, each with its own graphs and memory pool.
    A shape is captured the second time it is seen; moved or replaced weights
    drop every graph.
    """

    streams = 3
    max_shapes = 8

    def __init__(self):
        self._reset()
        self.disabled = False

    def _reset(self):
        self.graphs = OrderedDict()
        self.seen = set()
        self.weights = None
        self.pools = None
        self.side_streams = None

    def usable(self, tensors: list[torch.Tensor]) -> bool:
        if (
            self.disabled
            or torch.compiler.is_compiling()
            or not all(t.is_cuda for t in tensors)
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        # graphs read weights by address; offload, reload or replacement moves them
        weights = tuple(t.data_ptr() for t in tensors)
        if weights != self.weights:
            self._reset()
            self.weights = weights
        return True

    def encode(self, tiles: list[torch.Tensor], run) -> list[torch.Tensor]:
        outputs = [None] * len(tiles)
        replays = []
        for i, tile in enumerate(tiles):
            entries = self._graphs(tile, run)
            if entries is None:
                outputs[i] = run(tile)
            else:
                replays.append((i, tile, entries))
        if not replays:
            return outputs
        main = torch.cuda.current_stream(replays[0][1].device)
        if self.side_streams is None:
            self.side_streams = [
                torch.cuda.Stream(main.device) for _ in range(self.streams)
            ]
        for stream in self.side_streams:
            stream.wait_stream(main)
        for n, (i, tile, entries) in enumerate(replays):
            k = n % self.streams
            graph, static_tile, output = entries[k]
            # Allocated on the main stream, which waits for the side streams.
            outputs[i] = torch.empty_like(output)
            with torch.cuda.stream(self.side_streams[k]):
                static_tile.copy_(tile)
                graph.replay()
                outputs[i].copy_(output)
        for stream in self.side_streams:
            main.wait_stream(stream)
        return outputs

    def _graphs(self, tile, run):
        if self.disabled:
            return None
        key = (tuple(tile.shape), tile.dtype, tile.device)
        entries = self.graphs.get(key)
        if entries is None:
            if key not in self.seen:
                self.seen.add(key)
                return None
            try:
                entries = self._capture(tile, run)
            except Exception as e:
                logger.warning("Vidu S3 tile encode CUDA graphs disabled: %s", e)
                self.disabled = True
                return None
            self.graphs[key] = entries
            if len(self.graphs) > self.max_shapes:
                self.graphs.popitem(last=False)
        self.graphs.move_to_end(key)
        return entries

    def _capture(self, tile, run):
        device = tile.device
        # the side-stream warmup settles lazy allocations before capture
        warmup = torch.cuda.Stream(device)
        warmup.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup):
            run(tile.contiguous())
        torch.cuda.current_stream(device).wait_stream(warmup)
        if self.pools is None:
            self.pools = [torch.cuda.graph_pool_handle() for _ in range(self.streams)]
        entries = []
        for pool in self.pools:
            # Conditioning may capture in inference mode and feedback replay in no_grad.
            with torch.inference_mode(False):
                static_tile = tile.detach().clone(memory_format=torch.contiguous_format)
            graph = torch.cuda.CUDAGraph()
            # thread_local: the MP4 writer thread may use CUDA during capture
            with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                output = run(static_tile)
            entries.append((graph, static_tile, output))
        return entries


class ViduS3VideoCodec(nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["encoder.encoder.down_blocks", "decoder.decoder.up_blocks"]
    layerwise_offload_dit_group_enabled = False

    def __init__(
        self,
        teacher: Path,
        student: Path,
        group,
        config: VAEConfig | None = None,
        *,
        encode_dtype: torch.dtype = torch.bfloat16,
        decode_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.group = group
        config = config or VAEConfig()
        self.use_tiling = config.use_tiling
        self.tile_decode = (
            config.use_parallel_decode
            and not is_spatial_shard_parallel_decode_mode(config.parallel_decode_mode)
        )
        state = load_vidu_s3_vae_weights(teacher, student)
        unused = set(state)
        arch = ViduS3VAEArchConfig()
        # Feedback encoding between chunks must not clear the decoder's causal cache.
        for side, dtype in (
            ("encoder", encode_dtype),
            ("decoder", decode_dtype or encode_dtype),
        ):
            cfg = WanVAEConfig(
                arch_config=arch,
                load_encoder=side == "encoder",
                load_decoder=side == "decoder",
                use_parallel_encode=False,
                use_parallel_decode=side == "decoder"
                and config.use_parallel_decode
                and not self.tile_decode,
                parallel_decode_mode=config.parallel_decode_mode,
            )
            with torch.device("meta"):
                model = AutoencoderKLWan(cfg)
            weights = {name: state[name].to(dtype) for name in model.state_dict()}
            model.load_state_dict(weights, strict=True, assign=True)
            unused.difference_update(weights)
            setattr(self, side, model.eval().requires_grad_(False))
            mean = torch.tensor(arch.latents_mean, dtype=dtype).view(
                1, arch.z_dim, 1, 1, 1
            )
            std = torch.tensor(arch.latents_std, dtype=dtype).view_as(mean)
            self.register_buffer(f"{side}_mean", mean, persistent=False)
            self.register_buffer(f"{side}_inv_std", 1 / std, persistent=False)
        if unused:
            raise ValueError(f"Unused Vidu S3 VAE weights: {sorted(unused)}")
        self.fast_decoder = self._channels_last_decoder(self.decoder)
        self.tile_graphs = TileEncodeGraphs()
        self._encode_graphs = OrderedDict()
        self._encode_shapes = set()
        self._video_graph_weights = None
        self._encode_graphs_failed = False

    @staticmethod
    def _channels_last_decoder(decoder):
        """A copy of the decoder for quality levels above "exact".

        Its Conv3d weights are channels_last_3d, so cuDNN runs the same NDHWC
        kernels without transposing every input and output, and the Wan
        decoder's layout-preserving fast paths stay on. The math is unchanged
        but rounding order differs (about 68 dB PSNR on the Editing example),
        so quality="exact" keeps the original decoder.
        """
        fast = copy.deepcopy(decoder)
        gate = VaeFastPathGate()
        gate.enabled = True
        for module in fast.modules():
            if isinstance(module, nn.Conv3d):
                module.weight.data = module.weight.data.to(
                    memory_format=torch.channels_last_3d
                )
            module._sgl_gate = gate
        return fast

    def reset_decode_state(self):
        self.decoder.reset_causal_decode_state()
        self.fast_decoder.reset_causal_decode_state()

    def _raw_encode(self, pixels, *, use_cache: bool = True):
        if not use_cache:
            raw = getattr(self.encoder.encode, "__wrapped__", None)
            if raw is not None:
                return raw(self.encoder, pixels)
        return self.encoder.encode(pixels)

    def _select_tile_encoder(self, pixels, use_cache):
        eager = self._encode_tile if use_cache else self._encode_tile_uncached
        if (
            not pixels.is_cuda
            or pixels.size(2) == 1
            or self.layerwise_offload_managers
            or self._encode_graphs_failed
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return eager
        # A captured graph reads the original storages. Check addresses once per
        # local video slab, including normalization buffers used after encoding.
        tensors = [
            *self.encoder.parameters(),
            *self.encoder.buffers(),
            self.encoder_mean,
            self.encoder_inv_std,
        ]
        if not all(t.device == pixels.device for t in tensors):
            return eager
        weights = tuple(t.data_ptr() for t in tensors)
        if self._video_graph_weights != weights:
            self._encode_graphs.clear()
            self._encode_shapes.clear()
            self._video_graph_weights = weights
        return self._graphed_encode_tile

    def _encode_tile(self, pixels):
        posterior = self._raw_encode(pixels.contiguous())
        return (posterior.mode() - self.encoder_mean) * self.encoder_inv_std

    def _encode_tile_uncached(self, pixels):
        # The undecorated encode: a cache lookup would hash (and sync) inside
        # the capture. The stage caches the whole clip encode instead.
        posterior = self._raw_encode(pixels.contiguous(), use_cache=False)
        return (posterior.mode() - self.encoder_mean) * self.encoder_inv_std

    def _graphed_encode_tile(self, pixels):
        """Replay a CUDA graph of one video tile encode.

        The causal encoder launches tens of kernels per layer for every
        four-frame group, so a narrow edge tile spends most of its time on
        the CPU. A graph replays the same kernels on the same values, so the
        latents are bit-identical. A shape is captured the second time it
        appears, keeping one-off resolutions eager.
        """
        if self._encode_graphs_failed:
            return self._encode_tile_uncached(pixels)
        key = (tuple(pixels.shape), pixels.dtype, pixels.device)
        entry = self._encode_graphs.get(key)
        if entry is None:
            if key not in self._encode_shapes:
                self._encode_shapes.add(key)
                return self._encode_tile_uncached(pixels)
            if torch.cuda.mem_get_info(pixels.device)[0] < _ENCODE_GRAPH_MIN_FREE:
                return self._encode_tile_uncached(pixels)
            try:
                entry = self._capture_encode_tile(pixels)
            except RuntimeError as exc:
                logger.warning("Vidu S3 VAE encode graph capture failed: %s", exc)
                self._encode_graphs_failed = True
                return self._encode_tile_uncached(pixels)
            self._encode_graphs[key] = entry
            while len(self._encode_graphs) > _ENCODE_GRAPHS:
                self._encode_graphs.popitem(last=False)
        self._encode_graphs.move_to_end(key)
        graph, static, out = entry
        static.copy_(pixels)
        graph.replay()
        return out.clone()

    def _capture_encode_tile(self, pixels):
        with torch.inference_mode(False):
            static = pixels.detach().clone(memory_format=torch.contiguous_format)
        stream = torch.cuda.Stream(pixels.device)
        stream.wait_stream(torch.cuda.current_stream(pixels.device))
        with torch.cuda.stream(stream):
            self._encode_tile_uncached(static)
        torch.cuda.current_stream(pixels.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._encode_tile_uncached(static)
        return graph, static, out

    def _encode_tiles(
        self, pixels, *, use_cache: bool = True, batch_tiles: bool = False
    ):
        ys = range(0, pixels.size(-2), 192)
        xs = range(0, pixels.size(-1), 192)
        if batch_tiles and pixels.size(0) == 1:
            ys_list, xs_list = list(ys), list(xs)
            groups: dict[tuple[int, int], list[tuple[int, int, torch.Tensor]]] = {}
            for i, y in enumerate(ys_list):
                for j, x in enumerate(xs_list):
                    tile = pixels[..., y : y + 256, x : x + 256]
                    groups.setdefault((tile.size(-2), tile.size(-1)), []).append(
                        (i, j, tile)
                    )
            rows = [[None] * len(xs_list) for _ in range(len(ys_list))]
            # Cap concurrent tile batch size for long source clips while encoding
            # all single-frame feedback tiles of each shape in one forward pass.
            temporal_groups = max(1, (pixels.size(2) + 3) // 4)
            max_batch = max(1, 24 // temporal_groups)
            for items in groups.values():
                for start in range(0, len(items), max_batch):
                    chunk = items[start : start + max_batch]
                    batch_px = torch.cat([it[2] for it in chunk], dim=0).contiguous()
                    posterior = self._raw_encode(batch_px, use_cache=False)
                    latents = (
                        posterior.mode() - self.encoder_mean
                    ) * self.encoder_inv_std
                    for idx, (i, j, _) in enumerate(chunk):
                        rows[i][j] = latents[idx : idx + 1]
            return self._blend_tiles(
                [tile for row in rows for tile in row], pixels.size(-1)
            )

        tiles = [pixels[..., y : y + 256, x : x + 256] for y in ys for x in xs]
        if (
            pixels.is_cuda
            and pixels.size(2) == 1
            and not self.layerwise_offload_managers
            and self.tile_graphs.usable(
                [*self.encoder.parameters(), self.encoder_mean, self.encoder_inv_std]
            )
        ):
            # Cache the blended local frame. The gather across ranks is outside
            # this lookup and still runs on every rank.
            return cached_vae_call(
                self,
                "encode_tiles",
                (pixels,),
                lambda: self._blend_tiles(
                    self.tile_graphs.encode(tiles, self._encode_tile_uncached),
                    pixels.size(-1),
                ),
            )
        encode_tile = self._select_tile_encoder(pixels, use_cache)
        return self._blend_tiles([encode_tile(tile) for tile in tiles], pixels.size(-1))

    @staticmethod
    def _blend_tiles(tiles, width):
        columns = len(range(0, width, 192))
        rows = [tiles[i : i + columns] for i in range(0, len(tiles), columns)]
        for i, row in enumerate(rows):
            for j, tile in enumerate(row):
                for dim, previous in (
                    (-2, rows[i - 1][j] if i else None),
                    (-1, row[j - 1] if j else None),
                ):
                    if previous is None:
                        continue
                    overlap = min(4, tile.size(dim), previous.size(dim))
                    shape = [1] * tile.ndim
                    shape[dim] = overlap
                    w = torch.linspace(
                        0, 1, overlap, device=tile.device, dtype=tile.dtype
                    ).view(shape)
                    head = tile.narrow(dim, 0, overlap)
                    head.copy_(
                        previous.narrow(dim, previous.size(dim) - overlap, overlap)
                        * (1 - w)
                        + head * w
                    )
        return torch.cat(
            [torch.cat([tile[..., :12, :12] for tile in row], dim=-1) for row in rows],
            dim=-2,
        )

    def encode(
        self, pixels, *, image=False, use_cache: bool = True, batch_tiles: bool = False
    ):
        rank, size = dist.get_rank(self.group), dist.get_world_size(self.group)
        h, w = pixels.shape[-2:]
        pad_h, pad_w = (-h // 16) % size, (-w // 16) % size
        axis = -1 if pad_w <= pad_h else -2
        pad = min(pad_h, pad_w)
        original = pixels.size(axis) // 16
        width = (pixels.size(axis) + 16 * pad) // (16 * size)
        start = rank * width
        left = min(max(start - 1, 0), max(0, width * size - width - 2))
        end = min(left + width + 2, width * size)
        # Include the neighboring encoder tiles before moving the local pixels.
        slab = slice(left * 16, end * 16)
        local = pixels[..., slab] if axis == -1 else pixels[..., slab, :]
        missing = (end - left) * 16 - local.size(axis)
        if local.dtype == torch.uint8:
            local = local.float().div_(127.5).sub_(1)
        local = local.to(self.encoder_mean)
        if missing:
            local = F.pad(local, (0, missing) if axis == -1 else (0, 0, 0, missing))
        if not self.use_tiling or (
            image and local.size(-2) * local.size(-1) <= 1376 * 224
        ):
            encode_tile = self._select_tile_encoder(local, use_cache)
            z = encode_tile(local)
        else:
            z = self._encode_tiles(local, use_cache=use_cache, batch_tiles=batch_tiles)
        z = z.narrow(axis, start - left, width).contiguous()
        if size == 1:
            return z.float()
        parts = [torch.empty_like(z) for _ in range(size)]
        dist.all_gather(parts, z, group=self.group)
        return torch.cat(parts, dim=axis).narrow(axis, 0, original).float()

    def encode_feedback(self, pixels, *, batch_tiles: bool = False):
        """Encode a generated chunk-tail frame for the next refiner chunk.

        Skip per-tile posterior caching. The graphed encoder can cache the
        blended frame across requests with identical feedback pixels.
        """
        return self.encode(pixels, image=True, use_cache=False, batch_tiles=batch_tiles)

    def decode_chunk(self, z, *, fast=False):
        return self.decode_with_decoder(z, self.fast_decoder if fast else self.decoder)

    def decode_with_decoder(self, z, decoder):
        rank, size = dist.get_rank(self.group), dist.get_world_size(self.group)
        axis = -2 if z.size(-2) >= z.size(-1) else -1
        total = z.size(axis)
        if not self.tile_decode or size == 1 or total < size:
            return decoder.causal_decode(
                z.to(self.decoder_mean) / self.decoder_inv_std + self.decoder_mean
            )
        halo = 4
        if size >= 3 and total - 2 * halo >= size:
            base, rem = divmod(total - 2 * halo, size)
            widths = [base] * size
            widths[0] += halo
            widths[-1] += halo
            for i in range(rem):
                widths[1 + i % (size - 2)] += 1
        else:
            base, rem = divmod(total, size)
            widths = [base + int(i < rem) for i in range(size)]
        start = sum(widths[:rank])
        left = max(0, start - halo)
        end = min(total, start + widths[rank] + halo)
        local = (
            z.narrow(axis, left, end - left).to(self.decoder_mean)
            / self.decoder_inv_std
            + self.decoder_mean
        )
        pixels = decoder.causal_decode(local)
        pixels = pixels.narrow(
            axis, (start - left) * 16, widths[rank] * 16
        ).contiguous()
        pad = (max(widths) - widths[rank]) * 16
        padded = F.pad(pixels, (0, pad) if axis == -1 else (0, 0, 0, pad))
        parts = [torch.empty_like(padded) for _ in widths]
        dist.all_gather(parts, padded, group=self.group)
        return torch.cat(
            [part.narrow(axis, 0, width * 16) for part, width in zip(parts, widths)],
            dim=axis,
        )
