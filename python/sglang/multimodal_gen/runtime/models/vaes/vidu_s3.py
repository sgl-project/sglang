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
from sglang.multimodal_gen.runtime.loader.checkpoints.vidu_s3 import (
    load_vidu_s3_vae_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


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
            or torch.cuda.is_current_stream_capturing()
            or not all(t.is_cuda for t in tensors)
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
            static_tile = tile.clone(memory_format=torch.contiguous_format)
            graph = torch.cuda.CUDAGraph()
            # thread_local: the MP4 writer thread may use CUDA during capture
            with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
                output = run(static_tile)
            entries.append((graph, static_tile, output))
        return entries


# Graphs of the video encoder kept per codec, and the free memory a capture needs.
_ENCODE_GRAPHS = 4
_FAST_ENCODE_GRAPHS = 16
_ENCODE_GRAPH_MIN_FREE = 16 << 30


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
        self.tile_graphs = TileEncodeGraphs()
        self.fast_encoder = self._channels_last_model(self.encoder)
        self.fast_decoder = self._channels_last_decoder(self.decoder)
        self._encode_graphs = OrderedDict()
        self._encode_shapes = set()
        self._encode_graphs_failed = False
        self._encode_graph_weights = None
        self._fast_encode_graphs = OrderedDict()
        self._fast_encode_shapes = set()
        self._fast_encode_pool = None
        self._fast_encode_weights = None
        self._fast_encode_graphs_failed = False

    @staticmethod
    def _channels_last_model(model):
        """A channels_last_3d + Wan fast-path copy for quality levels above "exact".

        Installs platform Wan VAE fusions (RMSNorm+SiLU and channels_last
        upsamples) and converts Conv3d weights to channels_last_3d so cuDNN
        runs NDHWC kernels without per-layer transposes. The math is unchanged
        but rounding order differs (>60 dB PSNR), so quality="exact" keeps the
        unmodified original encoder/decoder bit-for-bit.
        """
        fast = copy.deepcopy(model)
        fast = current_platform.optimize_vae(fast)
        gate = VaeFastPathGate()
        gate.enabled = True
        for module in fast.modules():
            if isinstance(module, nn.Conv3d):
                module.weight.data = module.weight.data.to(
                    memory_format=torch.channels_last_3d
                )
            module._sgl_gate = gate
        return fast

    @classmethod
    def _channels_last_decoder(cls, decoder):
        return cls._channels_last_model(decoder)

    def reset_decode_state(self):
        self.decoder.reset_causal_decode_state()
        self.fast_decoder.reset_causal_decode_state()

    def _encode_graphs_usable(self) -> bool:
        if (
            self._encode_graphs_failed
            or self.layerwise_offload_managers
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        tensors = [
            *self.encoder.parameters(),
            self.encoder_mean,
            self.encoder_inv_std,
        ]
        if not all(t.is_cuda for t in tensors):
            return False
        # graphs read weights by address; offload, reload or replacement moves them
        weights = tuple(t.data_ptr() for t in tensors)
        if weights != self._encode_graph_weights:
            self._encode_graphs.clear()
            self._encode_shapes.clear()
            self._encode_graph_weights = weights
        return True

    def _encode_tile(self, pixels):
        if pixels.is_cuda and pixels.size(2) > 1 and self._encode_graphs_usable():
            return self._graphed_encode_tile(pixels)
        posterior = self.encoder.encode(pixels.contiguous())
        return (posterior.mode() - self.encoder_mean) * self.encoder_inv_std

    def _encode_tile_uncached(self, pixels):
        # The undecorated encode: a cache lookup would hash (and sync) inside
        # the capture. The stage caches the whole clip encode instead.
        posterior = type(self.encoder).encode.__wrapped__(self.encoder, pixels)
        return (posterior.mode() - self.encoder_mean) * self.encoder_inv_std

    def _graphed_encode_tile(self, pixels):
        """Replay a CUDA graph of one video tile encode.

        The causal encoder launches tens of kernels per layer for every
        four-frame group, so a narrow edge tile spends most of its time on
        the CPU. A graph replays the same kernels on the same values, so the
        latents are bit-identical. A shape is captured the second time it
        appears, keeping one-off resolutions eager; moved or replaced weights
        drop every graph.
        """
        key = (tuple(pixels.shape), pixels.dtype, pixels.device)
        entry = self._encode_graphs.get(key)
        if entry is None:
            if key not in self._encode_shapes:
                self._encode_shapes.add(key)
                return self._encode_tile_uncached(pixels.contiguous())
            if torch.cuda.mem_get_info(pixels.device)[0] < _ENCODE_GRAPH_MIN_FREE:
                return self._encode_tile_uncached(pixels.contiguous())
            try:
                entry = self._capture_encode_tile(pixels)
            except RuntimeError as exc:
                logger.warning("Vidu S3 VAE encode graph capture failed: %s", exc)
                self._encode_graphs_failed = True
                return self._encode_tile_uncached(pixels.contiguous())
            self._encode_graphs[key] = entry
            while len(self._encode_graphs) > _ENCODE_GRAPHS:
                self._encode_graphs.popitem(last=False)
        self._encode_graphs.move_to_end(key)
        graph, static, out = entry
        static.copy_(pixels)
        graph.replay()
        return out.clone()

    def _capture_encode_tile(self, pixels):
        static = pixels.contiguous().clone()
        stream = torch.cuda.Stream(pixels.device)
        stream.wait_stream(torch.cuda.current_stream(pixels.device))
        with torch.cuda.stream(stream):
            self._encode_tile_uncached(static)
        torch.cuda.current_stream(pixels.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._encode_tile_uncached(static)
        return graph, static, out

    def _encode_tiles(self, pixels):
        tiles = [
            pixels[..., y : y + 256, x : x + 256]
            for y in range(0, pixels.size(-2), 192)
            for x in range(0, pixels.size(-1), 192)
        ]
        if (
            pixels.size(2) == 1
            and not self.layerwise_offload_managers
            and self.tile_graphs.usable(
                [*self.encoder.parameters(), self.encoder_mean, self.encoder_inv_std]
            )
        ):
            # Replays skip the per-tile posterior cache, so cache the blended
            # frame: one digest instead of one per overlapping tile.
            return cached_vae_call(
                self,
                "encode_tiles",
                (pixels,),
                lambda: self._blend_tiles(
                    self.tile_graphs.encode(tiles, self._encode_tile), pixels.size(-1)
                ),
            )
        return self._blend_tiles(
            [self._encode_tile(tile) for tile in tiles], pixels.size(-1)
        )

    def _fast_encode_batch_uncached(self, pixels):
        posterior = type(self.fast_encoder).encode.__wrapped__(
            self.fast_encoder, pixels
        )
        return (posterior.mode() - self.encoder_mean) * self.encoder_inv_std

    def _fast_encode_graphs_usable(self) -> bool:
        if (
            self._fast_encode_graphs_failed
            or self.layerwise_offload_managers
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        tensors = [
            *self.fast_encoder.parameters(),
            self.encoder_mean,
            self.encoder_inv_std,
        ]
        if not all(t.is_cuda for t in tensors):
            return False
        weights = tuple(t.data_ptr() for t in tensors)
        if weights != self._fast_encode_weights:
            self._fast_encode_graphs.clear()
            self._fast_encode_shapes.clear()
            self._fast_encode_pool = None
            self._fast_encode_weights = weights
        return True

    def _capture_fast_encode_batch(self, pixels):
        static = pixels.contiguous(memory_format=torch.channels_last_3d).clone()
        stream = torch.cuda.Stream(pixels.device)
        stream.wait_stream(torch.cuda.current_stream(pixels.device))
        with torch.cuda.stream(stream):
            self._fast_encode_batch_uncached(static)
        torch.cuda.current_stream(pixels.device).wait_stream(stream)
        if self._fast_encode_pool is None:
            self._fast_encode_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._fast_encode_pool, stream=stream):
            out = self._fast_encode_batch_uncached(static)
        return graph, static, out

    def _encode_fast_tiles_chunk(self, chunk: list[torch.Tensor]) -> torch.Tensor:
        sample = chunk[0]
        batch = len(chunk)
        frames = sample.size(2)
        if sample.is_cuda and frames > 1 and self._fast_encode_graphs_usable():
            key = (
                batch,
                sample.size(1),
                frames,
                sample.size(3),
                sample.size(4),
                sample.dtype,
                sample.device,
            )
            entry = self._fast_encode_graphs.get(key)
            if entry is None:
                if key not in self._fast_encode_shapes:
                    self._fast_encode_shapes.add(key)
                elif (
                    torch.cuda.mem_get_info(sample.device)[0] >= _ENCODE_GRAPH_MIN_FREE
                ):
                    inp = (
                        sample.contiguous(memory_format=torch.channels_last_3d)
                        if batch == 1
                        else torch.cat(chunk, dim=0).contiguous(
                            memory_format=torch.channels_last_3d
                        )
                    )
                    try:
                        entry = self._capture_fast_encode_batch(inp)
                    except RuntimeError as exc:
                        logger.warning(
                            "Vidu S3 VAE fast encode graph capture failed: %s", exc
                        )
                        self._fast_encode_graphs_failed = True
                    else:
                        self._fast_encode_graphs[key] = entry
                        while len(self._fast_encode_graphs) > _FAST_ENCODE_GRAPHS:
                            self._fast_encode_graphs.popitem(last=False)
            if entry is not None:
                self._fast_encode_graphs.move_to_end(key)
                graph, static, out = entry
                for j, tile in enumerate(chunk):
                    static[j : j + 1].copy_(tile)
                graph.replay()
                return out.clone()
        inp = (
            sample.contiguous(memory_format=torch.channels_last_3d)
            if batch == 1
            else torch.cat(chunk, dim=0).contiguous(
                memory_format=torch.channels_last_3d
            )
        )
        return self._fast_encode_batch_uncached(inp)

    def _encode_tiles_fast_uncached(self, pixels):
        tiles = [
            pixels[..., y : y + 256, x : x + 256]
            for y in range(0, pixels.size(-2), 192)
            for x in range(0, pixels.size(-1), 192)
        ]
        frames = pixels.size(2)
        # Keep stacked tile inputs under ~600 MB while saturating GPU SMs.
        max_batch = 24 if frames == 1 else max(1, min(6, 1500 // max(1, frames)))
        groups: dict[tuple[int, int], list[tuple[int, torch.Tensor]]] = {}
        for idx, tile in enumerate(tiles):
            groups.setdefault((tile.size(-2), tile.size(-1)), []).append((idx, tile))
        outputs: list[torch.Tensor | None] = [None] * len(tiles)
        for items in groups.values():
            for off in range(0, len(items), max_batch):
                chunk = items[off : off + max_batch]
                z = self._encode_fast_tiles_chunk([tile for _, tile in chunk])
                for j, (idx, _) in enumerate(chunk):
                    outputs[idx] = z[j : j + 1]
        return self._blend_tiles(outputs, pixels.size(-1))

    def _encode_tiles_fast(self, pixels):
        if pixels.size(2) == 1 and not self.layerwise_offload_managers:
            return cached_vae_call(
                self,
                "encode_tiles_fast",
                (pixels,),
                lambda: self._encode_tiles_fast_uncached(pixels),
            )
        return self._encode_tiles_fast_uncached(pixels)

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

    def encode(self, pixels, *, image=False, fast=False):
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
            if fast:
                # Transfer 1-byte uint8 to the encoder device before FP32 scaling.
                local = (
                    local.to(self.encoder_mean.device, non_blocking=True)
                    .float()
                    .div_(127.5)
                    .sub_(1)
                )
            else:
                local = local.float().div_(127.5).sub_(1)
        local = local.to(self.encoder_mean)
        if missing:
            local = F.pad(local, (0, missing) if axis == -1 else (0, 0, 0, missing))
        use_fast = fast and local.is_cuda and not self.layerwise_offload_managers
        if not self.use_tiling or (
            image and local.size(-2) * local.size(-1) <= 1376 * 224
        ):
            z = (
                self._encode_fast_tiles_chunk([local])
                if use_fast
                else self._encode_tile(local)
            )
        else:
            z = (
                self._encode_tiles_fast(local)
                if use_fast
                else self._encode_tiles(local)
            )
        z = z.narrow(axis, start - left, width).contiguous()
        if size == 1:
            return z.float()
        parts = [torch.empty_like(z) for _ in range(size)]
        dist.all_gather(parts, z, group=self.group)
        return torch.cat(parts, dim=axis).narrow(axis, 0, original).float()

    def decode_chunk(self, z, *, fast=False):
        decoder = self.fast_decoder if fast else self.decoder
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
