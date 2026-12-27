# SPDX-License-Identifier: Apache-2.0
"""DM1-Flash vision runtime: exact GPU resize, fused BF16 ViT, CUDA graphs, clip feature cache."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.ipc.shared_frames import frame_digest
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
    DM1VisionEncoder,
    _tp_all_reduce,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy import PreparedView

logger = init_logger(__name__)

# A clip is one temporal patch: two frames, or one still image repeated.
Clip = tuple[np.ndarray, np.ndarray]
Size = tuple[int, int]
ClipKey = tuple[bytes, bytes, int, int]

# A 16-frame episode needs up to 34 shapes with four cameras of two sizes.
_MAX_GRAPHS = 48
_MAX_SEEN_SHAPES = 64
_HOST_THREADS = 8
# cuBLAS sums a matmul with few rows in another order (splitK, seen up to 124 rows in
# version 13.4), so smaller batches are padded to keep a clip's features independent of its batch.
_MIN_BATCH_PATCHES = 512


def resize_bicubic_uint8_cpu(
    frames_nhwc: np.ndarray, out_h: int, out_w: int
) -> torch.Tensor:
    """Antialiased bicubic uint8 resize of ``[N, H, W, 3]`` to ``[N, 3, out_h, out_w]``."""
    writable = np.array(frames_nhwc, dtype=np.uint8, copy=True, order="C")
    tensor = torch.from_numpy(writable).permute(0, 3, 1, 2)
    if tensor.shape[-2] == out_h and tensor.shape[-1] == out_w:
        return tensor
    return F.interpolate(
        tensor,
        size=(out_h, out_w),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )


class ClipFeatureCache:
    """LRU of merged ViT tokens per clip, bounded by the bytes of the stored tensors.

    A feature depends only on the two frames, the target size, and the weights, so
    a clip keeps its feature wherever it sits in later history windows.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self._entries: OrderedDict[ClipKey, torch.Tensor] = OrderedDict()

    def get(self, key: ClipKey) -> torch.Tensor | None:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
        return entry

    def put(self, key: ClipKey, features: torch.Tensor) -> None:
        if key in self._entries or features.nbytes > self.max_bytes:
            return
        try:
            self._entries[key] = features.clone()
        except torch.OutOfMemoryError:
            return
        self.used_bytes += features.nbytes
        while self.used_bytes > self.max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self.used_bytes -= evicted.nbytes

    def clear(self) -> None:
        self._entries.clear()
        self.used_bytes = 0


class _RotaryTables(msgspec.Struct):
    # Position tables of one grid. The rotary tables repeat once per clip of the batch.
    learned: torch.Tensor  # [patches, width], fp32
    cos: torch.Tensor  # [clips * patches, head_dim / 2], fp32
    sin: torch.Tensor


class _VitGraph(msgspec.Struct):
    graph: torch.cuda.CUDAGraph
    patches: torch.Tensor
    tables: _RotaryTables
    output: torch.Tensor


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)


def _select_attention(
    heads: int, head_dim: int, device: torch.device
) -> Callable[..., torch.Tensor]:
    # PyTorch ships FlashAttention-2, which cannot use the warp-group matmul of Hopper.
    # FlashAttention-4 uses it. Tensors are [clips, patches, heads, head_dim].
    if torch.cuda.get_device_capability(device)[0] != 9:
        return _sdpa
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_varlen_func,
        )

        # Compile at load, so a build failure selects SDPA before serving.
        probe = torch.zeros(
            (1, 1, heads, head_dim), dtype=torch.bfloat16, device=device
        )
        flash_attn_varlen_func(probe, probe, probe)
    except Exception as exc:  # a JIT build fails with many exception types
        logger.warning("DM1-Flash ViT uses SDPA: %s", exc)
        return _sdpa
    return flash_attn_varlen_func


class FusedVit:
    """BF16 ViT with fused launches, replayed from bounded CUDA graphs.

    The residual stream stays FP32 and every kernel accumulates in FP32. Eager and
    graph runs launch the same kernels. A shape is captured the second time it
    appears, so one-off camera sizes run eagerly.
    """

    def __init__(self, visual: DM1VisionEncoder) -> None:
        from sglang.kernels.ops.attention.vision_rope import apply_fused_qk_neox_rope
        from sglang.kernels.ops.diffusion import fused_linear_gelu_tanh
        from sglang.kernels.ops.layernorm.residual_layernorm import (
            _jit_residual_layernorm_module,
            residual_layernorm,
        )

        # Compile at load, so a build failure selects the eager ViT before serving.
        _jit_residual_layernorm_module(visual.cfg.vision_hidden_size)
        self._rope = apply_fused_qk_neox_rope
        self._linear_gelu = fused_linear_gelu_tanh
        self._residual_norm = residual_layernorm
        self._visual = visual
        block = visual.blocks[0]
        self._attend = _select_attention(
            block.num_heads, block.head_dim, block.norm1.weight.device
        )
        self._patch_weight = visual.patch_embed.proj.weight.flatten(1).contiguous()
        self._graphs: OrderedDict[tuple[int, int, int], _VitGraph] = OrderedDict()
        # False marks a shape whose capture failed.
        self._seen: OrderedDict[tuple[int, int, int], bool] = OrderedDict()
        self._pool = torch.cuda.graph_pool_handle()

    def _tables(self, clips: int, size: Size) -> _RotaryTables:
        patch = self._visual.patch_size
        learned, cos, sin = self._visual._positions(size[0] // patch, size[1] // patch)
        half = cos.shape[-1] // 2
        return _RotaryTables(
            learned=learned,
            cos=cos[:, 0, :half].repeat(clips, 1),
            sin=sin[:, 0, :half].repeat(clips, 1),
        )

    def _forward(self, patches: torch.Tensor, tables: _RotaryTables) -> torch.Tensor:
        visual = self._visual
        spatial, width = tables.learned.shape
        clips = patches.shape[0] // spatial
        delta = F.linear(patches, self._patch_weight, visual.patch_embed.proj.bias)
        residual = tables.learned.repeat(clips, 1)
        for block in visual.blocks:
            normed = self._residual_norm(
                residual, delta, block.norm1.weight, block.norm1.bias, 1e-6
            )
            heads, head_dim = block.num_heads, block.head_dim
            qkv = block.attn.qkv(normed).view(-1, 3, heads, head_dim)
            q, k = self._rope(qkv[:, 0], qkv[:, 1], tables.cos, tables.sin)
            q, k, v = (
                t.view(clips, spatial, heads, head_dim) for t in (q, k, qkv[:, 2])
            )
            delta = block.attn.proj(self._attend(q, k, v).reshape(-1, width))
            normed = self._residual_norm(
                residual, delta, block.norm2.weight, block.norm2.bias, 1e-6
            )
            fc1, fc2 = block.mlp.linear_fc1, block.mlp.linear_fc2
            delta = fc2(self._linear_gelu(normed, fc1.weight, fc1.bias))
        merger = visual.merger
        merged = self._residual_norm(
            residual, delta, merger.norm.weight, merger.norm.bias, 1e-6
        ).view(-1, width * visual.merge_size**2)
        return merger.linear_fc2(F.gelu(merger.linear_fc1(merged)))

    def _capture(self, shape: tuple[int, int, int], rows: int, dim: int) -> None:
        if len(self._graphs) >= _MAX_GRAPHS:
            # A graph must finish on the device before its executable is destroyed.
            torch.cuda.synchronize(self._patch_weight.device)
            self._graphs.popitem(last=False)
        # Normal tensors stay writable from later calls in either autograd mode.
        with torch.inference_mode(False), torch.no_grad():
            static = torch.zeros(
                (rows, dim), dtype=torch.bfloat16, device=self._patch_weight.device
            )
            tables = self._tables(shape[0], shape[1:])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                output = self._forward(static, tables)
        self._graphs[shape] = _VitGraph(
            graph=graph, patches=static, tables=tables, output=output
        )

    def _lookup(
        self, shape: tuple[int, int, int], rows: int, dim: int
    ) -> _VitGraph | None:
        if shape not in self._graphs:
            capturable = self._seen.get(shape)
            if capturable is None:
                self._seen[shape] = True
                if len(self._seen) > _MAX_SEEN_SHAPES:
                    self._seen.popitem(last=False)
            if not capturable:
                return None
            try:
                self._capture(shape, rows, dim)
            except RuntimeError as exc:
                logger.warning("DM1-Flash ViT capture failed for %s: %s", shape, exc)
                self._seen[shape] = False
                return None
        self._graphs.move_to_end(shape)
        return self._graphs[shape]

    def encode(
        self, frames: torch.Tensor, size: Size, *, use_graph: bool
    ) -> torch.Tensor:
        """Encode normalized FP32 patches ``[clips, 2, patches, 3, patch_pixels]``."""
        clips, temporal, spatial, channels, pixels = frames.shape
        batch = max(clips, -(-_MIN_BATCH_PATCHES // spatial))
        rows, dim = batch * spatial, channels * temporal * pixels
        entry = self._lookup((batch, *size), rows, dim) if use_graph else None
        patches = (
            torch.zeros((rows, dim), dtype=torch.bfloat16, device=frames.device)
            if entry is None
            else entry.patches
        )
        # Conv3d weight order is (channel, temporal, y, x).
        patches.view(batch, spatial, channels, temporal, pixels)[:clips].copy_(
            frames.permute(0, 2, 3, 1, 4)
        )
        merged_rows = clips * spatial // self._visual.merge_size**2
        if entry is None:
            return self._forward(patches, self._tables(batch, size))[:merged_rows]
        entry.graph.replay()
        # Two groups of one request can share a shape, and so a graph output.
        return entry.output[:merged_rows].clone()


class _PendingGroup(msgspec.Struct):
    # Rank-local features of the clips `indices` that share one target size.
    indices: list[int]
    rows_per_clip: int
    local: torch.Tensor


class DM1VisionRuntime:
    """Encode camera views of one request, reusing features of repeated history clips."""

    def __init__(
        self,
        visual: DM1VisionEncoder,
        device: torch.device,
        compute_dtype: torch.dtype,
        *,
        feature_cache_bytes: int = 0,
    ) -> None:
        self.visual = visual
        self.device = device
        self.compute_dtype = compute_dtype
        self.cache: ClipFeatureCache | None = None
        self._threads = ThreadPoolExecutor(
            max_workers=min(_HOST_THREADS, os.cpu_count() or 1),
            thread_name_prefix="dm1-vision",
        )
        self._resize_rgb: Callable[..., torch.Tensor] | None = None
        self._fused: FusedVit | None = None
        self._side_stream: torch.cuda.Stream | None = None
        self._pixel_lut: torch.Tensor | None = None
        if device.type == "cuda" and torch.version.hip is None:
            self._init_cuda()
        # Reuse needs features that do not depend on their batch, see _MIN_BATCH_PATCHES.
        if (
            feature_cache_bytes > 0
            and self._fused is not None
            and torch.cuda.get_device_capability(device)[0] == 9
        ):
            self.cache = ClipFeatureCache(feature_cache_bytes)

    def _init_cuda(self) -> None:
        self._side_stream = torch.cuda.Stream(device=self.device)
        try:
            from sglang.kernels.ops.mm.process import resize_rgb
        except ImportError as exc:
            logger.warning("DM1-Flash resizes frames on the CPU: %s", exc)
            return
        self._resize_rgb = resize_rgb
        if self.compute_dtype != torch.bfloat16:
            return
        try:
            self._fused = FusedVit(self.visual)
        except Exception as exc:  # a JIT build fails with many exception types
            logger.warning("DM1-Flash uses the eager ViT: %s", exc)
            return
        levels = torch.arange(256, dtype=torch.float32, device=self.device)
        self._pixel_lut = ((levels - 127.5) / 127.5).repeat(3, 1)

    def _upload(self, frames: list[np.ndarray]) -> torch.Tensor:
        staging = torch.empty(
            (len(frames), *frames[0].shape), dtype=torch.uint8, pin_memory=True
        )
        list(self._threads.map(np.copyto, staging.numpy(), frames))
        return staging.to(self.device, non_blocking=True)

    def _resize_group(self, frames: list[np.ndarray], size: Size) -> torch.Tensor:
        if self._resize_rgb is None:
            return resize_bicubic_uint8_cpu(np.stack(frames), *size).to(self.device)
        source = self._upload(frames)
        if self._pixel_lut is None:
            return self._resize_rgb(
                source, *size, filter="bicubic", reference="torchvision"
            ).permute(0, 3, 1, 2)
        patch = self.visual.patch_size
        return self._resize_rgb(
            source,
            *size,
            filter="bicubic",
            reference="torchvision",
            lut=self._pixel_lut,
            patches=(patch, self.visual.merge_size, 1),
        ).view(len(frames), -1, 3, patch * patch)

    def _load_clips(self, clips: list[Clip], size: Size) -> torch.Tensor:
        # [clips, 2, ...]: uint8 pixels, or patches for the fused ViT.
        still = all(first is second for first, second in clips)
        frames = (
            [first for first, _ in clips]
            if still
            else [frame for clip in clips for frame in clip]
        )
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for index, frame in enumerate(frames):
            by_shape.setdefault(frame.shape, []).append(index)
        groups = [
            self._resize_group([frames[i] for i in indices], size)
            for indices in by_shape.values()
        ]
        if len(groups) == 1:
            resized = groups[0]
        else:
            resized = groups[0].new_empty((len(frames), *groups[0].shape[1:]))
            for indices, group in zip(by_shape.values(), groups):
                resized[torch.tensor(indices, device=self.device)] = group
        if still:
            return resized.unsqueeze(1).expand(-1, 2, *resized.shape[1:])
        return resized.reshape(len(clips), 2, *resized.shape[1:])

    def _encode_local(
        self, clips: list[Clip], size: Size, *, use_graph: bool, overlap: bool
    ) -> torch.Tensor:
        if self._side_stream is None or not overlap:
            frames = self._load_clips(clips, size)
        else:
            # Upload and resize while the current views run on the main stream.
            with torch.cuda.stream(self._side_stream):
                frames = self._load_clips(clips, size)
            stream = torch.cuda.current_stream(self.device)
            stream.wait_stream(self._side_stream)
            frames.record_stream(stream)
        if self._fused is None:
            return self.visual._encode_local_tubelets(frames)
        return self._fused.encode(frames, size, use_graph=use_graph)

    def _launch(
        self,
        clips: list[Clip],
        sizes: list[Size],
        indices: list[int],
        *,
        use_graph: bool,
        overlap: bool,
    ) -> list[_PendingGroup]:
        # Ranks run equal clip counts, so a short share repeats a clip.
        by_size: dict[Size, list[int]] = {}
        for index in indices:
            by_size.setdefault(sizes[index], []).append(index)
        merge_unit = self.visual.patch_size * self.visual.merge_size
        pending = []
        for size, members in by_size.items():
            local = members
            if self.visual.tp_size > 1 and len(members) > 1:
                per_rank = -(-len(members) // self.visual.tp_size)
                start = self.visual.tp_rank * per_rank
                local = members[start : start + per_rank]
                local = local + members[:1] * (per_rank - len(local))
            pending.append(
                _PendingGroup(
                    indices=members,
                    rows_per_clip=(size[0] // merge_unit) * (size[1] // merge_unit),
                    local=self._encode_local(
                        [clips[i] for i in local],
                        size,
                        use_graph=use_graph,
                        overlap=overlap,
                    ),
                )
            )
        return pending

    def _collect(
        self, pending: list[_PendingGroup], features: list[torch.Tensor | None]
    ) -> None:
        for group in pending:
            merged = group.local
            if len(group.indices) > 1:
                merged = self.visual.gather_tubelets(merged)
            for slot, index in enumerate(group.indices):
                start = slot * group.rows_per_clip
                features[index] = merged[start : start + group.rows_per_clip]

    def _clip_keys(self, clips: list[Clip], sizes: list[Size]) -> list[ClipKey]:
        # An odd history repeats its last frame, so hash each array once.
        frames = {id(frame): frame for clip in clips for frame in clip}
        digests = dict(zip(frames, self._threads.map(frame_digest, frames.values())))
        return [
            (digests[id(first)], digests[id(second)], *size)
            for (first, second), size in zip(clips, sizes)
        ]

    def _agree(self, ok: bool, hits: list[bool]) -> list[bool]:
        # A failed rank votes before it raises, so no other rank waits in a gather.
        all_ok = ok
        if self.visual.tp_size > 1:
            # The side stream keeps this exchange from waiting for queued ViT work.
            with torch.cuda.stream(self._side_stream):
                votes = torch.tensor([ok, *hits], dtype=torch.int32, device=self.device)
                votes = _tp_all_reduce(votes, self.visual.tp_size, self.visual.tp_group)
                all_ok, *hits = [
                    count == self.visual.tp_size for count in votes.tolist()
                ]
        if ok and not all_ok:
            raise RuntimeError("DM1-Flash vision encoding failed on another TP rank")
        return hits

    def _join(self, features: list[torch.Tensor | None]) -> torch.Tensor:
        if not features:
            return torch.empty(
                (0, self.visual.cfg.vision_out_hidden_size),
                dtype=self.compute_dtype,
                device=self.device,
            )
        return torch.cat([f for f in features if f is not None], dim=0)

    def encode(
        self, views: list[PreparedView], *, use_graph: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the merged tokens of the current views and of the history clips."""
        stills = [(view.current_rgb, view.current_rgb) for view in views]
        clips: list[Clip] = []
        sizes: list[Size] = []
        for view in views:
            frames = list(view.history_rgbs)
            if len(frames) % 2 != 0:
                frames.append(frames[-1])
            clips.extend(zip(frames[::2], frames[1::2]))
            sizes.extend([view.video_size] * (len(frames) // 2))

        clip_groups: list[_PendingGroup] = []
        keys: list[ClipKey] = []
        features: list[torch.Tensor | None] = [None] * len(clips)
        try:
            image_groups = self._launch(
                stills,
                [view.image_size for view in views],
                list(range(len(stills))),
                use_graph=use_graph,
                overlap=False,
            )
            if self.cache is not None:
                keys = self._clip_keys(clips, sizes)
                features = [self.cache.get(key) for key in keys]
        except Exception:
            self._agree(False, [False] * len(clips))
            raise
        hits = self._agree(True, [entry is not None for entry in features])
        features = [entry if hit else None for entry, hit in zip(features, hits)]
        misses = [index for index, hit in enumerate(hits) if not hit]
        if misses:
            try:
                clip_groups = self._launch(
                    clips, sizes, misses, use_graph=use_graph, overlap=True
                )
            except Exception:
                self._agree(False, [])
                raise
            self._agree(True, [])
        image_features: list[torch.Tensor | None] = [None] * len(stills)
        self._collect(image_groups, image_features)
        self._collect(clip_groups, features)
        if self.cache is not None:
            for index in misses:
                self.cache.put(keys[index], features[index])
        return self._join(image_features), self._join(features)


def encode_dm1_vision_views(
    visual: DM1VisionEncoder,
    views: list[PreparedView],
    device: torch.device,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize and encode multi-camera current and history views across TP ranks."""
    return DM1VisionRuntime(visual, device, compute_dtype).encode(views)
