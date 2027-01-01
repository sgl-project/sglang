"""SSD tier under the HiSparse host pool for block-sparse MHA (MiniMax M3).

Closed blocks live on SSD, and the host pool of every layer becomes a cache of
block frames. A frame is ``block_tokens`` contiguous host slots of one layer, so
one block of one layer moves as one K and one V transfer. Host slot layout of
every layer:

    [open frames: 2 * max_reqs | cached frames: frames_per_layer | staging frames]

Request ``r`` backs up decode tokens of block ``b`` into open frame
``2 * r + b % 2`` of all layers, so the eager per-token backup keeps using one
host slot for all layers. Cached frames hold blocks read back from SSD and are
evicted LRU. Staging frames carry prefilled blocks on their way to SSD. Each
(request slot, block) has a static extent on SSD, so the files need no allocator.

Decode swap-in of one layer: plan (fused kernel, ``skip_io``) -> resolve
(frames, SSD reads) -> SSD I/O engine run -> planned copy. All four are
stream-ordered launches without host synchronization, so a decode step stays
CUDA-graph capturable.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import msgspec
import torch

from sglang.kernels.ops.kvcache.hisparse import (
    copy_cache_planned_mha,
    load_blocks_to_device_buffer_mha,
)
from sglang.kernels.ops.kvcache.hisparse_ssd import (
    ERROR_OUT_OF_FRAMES,
    IO_OP_WRITE,
    IO_REQ_WORDS,
    SSD_IO_ERRORS,
    SSD_POS_BASE,
    open_ssd_io_engine,
    resolve_ssd_misses,
)
from sglang.srt.utils import get_device_module

device_module = get_device_module()

_INT32_MAX = 2**31 - 1
# Arbitrary; more CTAs than the prefetch copy's 4, since this copy is on the
# decode critical path.
_COPY_NUM_BLOCKS = 16
# Measured on one NVMe drive: 64 blocking 64 KiB random reads match its io_uring
# throughput at queue depth 64.
_IO_THREADS = 64
# O_DIRECT alignment of host addresses, file offsets and lengths.
_DIRECT_IO_ALIGN = 4096


class HiSparseSSDConfig(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """The ``ssd`` entry of ``--hisparse-config``."""

    # One file per path, blocks striped over them; each must contain "{rank}",
    # which expands to a rank unique within the server, replica DP included.
    paths: list[str]
    # Cached host frames per layer, on top of the 2 * max_reqs open-block frames.
    frames_per_layer: int
    # Frames per layer kept free at the start of a step: at least bs * top-k blocks.
    free_reserve: int
    # Frames per layer that stage prefilled blocks on their way to SSD.
    staging_frames: int = 32


class HiSparseSSDSpec(msgspec.Struct, frozen=True, kw_only=True):
    config: HiSparseSSDConfig
    # The model's sparse attention shape: tokens per block, blocks selected per step.
    block_tokens: int
    top_k_blocks: int

    def host_tokens_needed(self, *, max_reqs: int) -> int:
        """Host pool slots per layer for the open, cached and staging frames."""
        frames = (
            2 * max_reqs + self.config.frames_per_layer + self.config.staging_frames
        )
        return frames * self.block_tokens


def resolve_hisparse_ssd_spec(
    *, ssd_config: Optional[HiSparseSSDConfig], hf_config
) -> Optional[HiSparseSSDSpec]:
    """The SSD tier for this MiniMax M3 model, or None when it is off."""
    if ssd_config is None:
        return None
    from sglang.srt.configs.model_config import get_minimax_sparse_attention_config

    sparse_cfg = get_minimax_sparse_attention_config(hf_config)
    return HiSparseSSDSpec(
        config=ssd_config,
        block_tokens=sparse_cfg["sparse_block_size"],
        top_k_blocks=sparse_cfg["sparse_topk_blocks"],
    )


def build_hisparse_ssd_tier(
    *,
    spec: HiSparseSSDSpec,
    host_k: list[torch.Tensor],
    host_v: list[torch.Tensor],
    max_reqs: int,
    max_context_len: int,
    swap_in_block_size: int,
    device: torch.device,
    rank: int,
) -> HiSparseSSDTier:
    """Open this rank's SSD files and build its tier over the host pool."""
    paths = [path.format(rank=rank) for path in spec.config.paths]
    max_blocks = (max_context_len + spec.block_tokens - 1) // spec.block_tokens
    block_bytes = spec.block_tokens * host_k[0].stride(0) * host_k[0].element_size()
    exts_per_file = (max_reqs * max_blocks + len(paths) - 1) // len(paths)
    file_bytes = exts_per_file * len(host_k) * 2 * block_bytes
    for path in paths:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            # Sparse: extents take disk space only once a block is written.
            if os.fstat(fd).st_size < file_bytes:
                os.ftruncate(fd, file_bytes)
        finally:
            os.close(fd)
    return HiSparseSSDTier(
        config=spec.config,
        host_k=host_k,
        host_v=host_v,
        max_reqs=max_reqs,
        max_context_len=max_context_len,
        block_tokens=spec.block_tokens,
        num_top_k_blocks=spec.top_k_blocks,
        swap_in_block_size=swap_in_block_size,
        device=device,
        paths=paths,
    )


class HiSparseSSDTier:
    """Per-layer host block frames over SSD extents for one TP rank."""

    def __init__(
        self,
        *,
        config: HiSparseSSDConfig,
        host_k: list[torch.Tensor],
        host_v: list[torch.Tensor],
        max_reqs: int,
        max_context_len: int,
        block_tokens: int,
        num_top_k_blocks: int,
        swap_in_block_size: int,
        device: torch.device,
        paths: list[str],
    ):
        self.num_layers = len(host_k)
        self.swap_in_block_size = swap_in_block_size
        self.block_tokens = block_tokens
        self.item_size_bytes = host_k[0].stride(0) * host_k[0].element_size()
        self.block_bytes = block_tokens * self.item_size_bytes
        self.max_reqs = max_reqs
        self.max_blocks = (max_context_len + block_tokens - 1) // block_tokens
        self.num_files = len(config.paths)
        self.num_open_frames = 2 * max_reqs
        self.num_frames = self.num_open_frames + config.frames_per_layer
        self.free_reserve = config.free_reserve
        self.staging_frames = config.staging_frames
        self.staging_slot_base = self.num_frames * block_tokens
        assert 0 < config.free_reserve <= config.frames_per_layer
        assert config.staging_frames > 0
        staging_end = self.staging_slot_base + self.staging_frames * block_tokens
        assert all(t.size(0) >= staging_end for t in host_k + host_v)
        self.device = device
        self.host_k = host_k
        self.host_v = host_v
        self.host_k_addrs = [t.data_ptr() for t in host_k]
        self.host_v_addrs = [t.data_ptr() for t in host_v]
        regions = host_k + host_v
        if self.block_bytes % _DIRECT_IO_ALIGN or any(
            t.data_ptr() % _DIRECT_IO_ALIGN for t in regions
        ):
            raise ValueError(
                "The HiSparse SSD tier needs every host layer and block "
                f"{_DIRECT_IO_ALIGN}-byte aligned for O_DIRECT."
            )
        # Separate engines, so reads never queue behind write-back.
        self.read_io = open_ssd_io_engine(
            paths=paths, writable=False, num_threads=_IO_THREADS, regions=regions
        )
        self.write_io = open_ssd_io_engine(
            paths=paths, writable=True, num_threads=_IO_THREADS, regions=regions
        )

        self._init_frame_tables()
        self._init_swap_in_buffers(
            max_context_len=max_context_len, num_top_k_blocks=num_top_k_blocks
        )
        self._staging_slots = torch.arange(
            self.staging_slot_base, staging_end, dtype=torch.int64, device=device
        )
        self._write_stream = device_module.Stream(device=device)
        self._write_events: dict[tuple[int, int], device_module.Event] = {}

    def _init_frame_tables(self) -> None:
        layers, frames = self.num_layers, self.num_frames
        i32 = dict(dtype=torch.int32, device=self.device)
        # [layer, req slot, block] -> frame, -1 when not in host memory. The
        # trailing element of the flat buffer is a write sink for masked scatters.
        self._frame_of_flat = torch.full(
            (layers * self.max_reqs * self.max_blocks + 1,), -1, **i32
        )
        self.frame_of = self._frame_of_flat[:-1].view(
            layers, self.max_reqs, self.max_blocks
        )
        self._layer_frame_of_offset = (
            torch.arange(layers, dtype=torch.int64, device=self.device)[:, None]
            * self.max_reqs
            * self.max_blocks
        )
        # [layer, frame] -> req slot * max_blocks + block, -1 when free.
        self.frame_owner = torch.full(
            (layers, frames), -1, dtype=torch.int64, device=self.device
        )
        # [layer, frame] -> decode step of the last read, the LRU clock.
        self.last_use = torch.zeros((layers, frames), **i32)
        self.step = torch.zeros((1,), **i32)
        # Per-layer stack of free cached frames; open frames are never on it.
        cached = torch.arange(self.num_open_frames, frames, **i32)
        self.free_frames = torch.full((layers, frames + 1), -1, **i32)
        self.free_frames[:, : cached.numel()] = cached
        self.free_count = torch.full((layers,), cached.numel(), **i32)
        self._reserve_lanes = torch.arange(self.free_reserve, device=self.device)
        self.error = torch.zeros((1,), **i32)
        # Read one step late, so checking it never waits on the device.
        self._error_host = torch.zeros((1,), dtype=torch.int32, pin_memory=True)

    def _init_swap_in_buffers(
        self, *, max_context_len: int, num_top_k_blocks: int
    ) -> None:
        # Request host-location table for the plan-only pass: every position p
        # reads SSD_POS_BASE - p, so a recorded miss names its own token.
        self.encoded_host_locs = (
            (
                SSD_POS_BASE
                - torch.arange(max_context_len, dtype=torch.int64, device=self.device)
            )
            .expand(self.max_reqs, -1)
            .contiguous()
        )
        plan_width = num_top_k_blocks * self.block_tokens
        self.miss_src = torch.empty(
            (self.max_reqs, plan_width), dtype=torch.int64, device=self.device
        )
        self.miss_dst = torch.empty(
            (self.max_reqs, plan_width), dtype=torch.int32, device=self.device
        )
        self.miss_count = torch.zeros(
            (self.max_reqs,), dtype=torch.int32, device=self.device
        )
        self.io_reqs = torch.zeros(
            (2 * self.max_reqs * num_top_k_blocks, IO_REQ_WORDS),
            dtype=torch.int64,
            device=self.device,
        )
        self.io_count = torch.zeros((1,), dtype=torch.int32, device=self.device)

    # ===== Decode read path =====

    def swap_in(
        self,
        *,
        layer: int,
        top_k_blocks: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        num_real_reqs: torch.Tensor,
        device_buffer_tokens: torch.Tensor,
        device_buffer_locs: torch.Tensor,
        lru_slots: torch.Tensor,
        top_k_device_locs: torch.Tensor,
        device_k: torch.Tensor,
        device_v: torch.Tensor,
        hot_buffer_size: int,
    ) -> None:
        """Bring one layer's selected blocks into the hot buffer from host or SSD."""
        bs = top_k_blocks.size(0)
        miss_src = self.miss_src[:bs]
        miss_dst = self.miss_dst[:bs]
        miss_count = self.miss_count[:bs]
        # Plan only: record each miss, with miss_src naming its token position.
        load_blocks_to_device_buffer_mha(
            top_k_blocks=top_k_blocks,
            device_buffer_tokens=device_buffer_tokens,
            host_cache_locs=self.encoded_host_locs,
            device_buffer_locs=device_buffer_locs,
            host_cache_k=self.host_k[layer],
            host_cache_v=self.host_v[layer],
            device_buffer_k=device_k,
            device_buffer_v=device_v,
            top_k_device_locs=top_k_device_locs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            lru_slots=lru_slots,
            item_size_bytes=self.item_size_bytes,
            hot_buffer_size=hot_buffer_size,
            sparse_block_size=self.block_tokens,
            block_size=self.swap_in_block_size,
            num_real_reqs=num_real_reqs,
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
            skip_io=True,
        )
        resolve_ssd_misses(
            miss_src=miss_src,
            miss_count=miss_count,
            top_k_blocks=top_k_blocks,
            req_pool_indices=req_pool_indices,
            num_real_reqs=num_real_reqs,
            frame_of=self.frame_of[layer],
            frame_owner=self.frame_owner[layer],
            last_use=self.last_use[layer],
            step=self.step,
            free_frames=self.free_frames[layer],
            free_count=self.free_count[layer : layer + 1],
            io_reqs=self.io_reqs,
            io_count=self.io_count,
            error=self.error,
            layer=layer,
            num_layers=self.num_layers,
            host_k_addr=self.host_k_addrs[layer],
            host_v_addr=self.host_v_addrs[layer],
            item_size_bytes=self.item_size_bytes,
            block_tokens=self.block_tokens,
            num_files=self.num_files,
        )
        self.read_io.run(self.io_reqs, self.io_count)
        copy_cache_planned_mha(
            miss_src=miss_src,
            miss_dst=miss_dst,
            miss_count=miss_count,
            num_real_reqs=num_real_reqs,
            host_cache_k=self.host_k[layer],
            host_cache_v=self.host_v[layer],
            device_buffer_k=device_k,
            device_buffer_v=device_v,
            item_size_bytes=self.item_size_bytes,
            num_blocks=_COPY_NUM_BLOCKS,
        )

    def begin_step(self) -> None:
        """Advance the LRU clock and evict cold frames down to the free reserve."""
        if int(self._error_host[0]) & ERROR_OUT_OF_FRAMES:
            raise RuntimeError(
                "HiSparse SSD tier ran out of free host frames; raise free_reserve "
                "to at least batch size * top-k blocks, and frames_per_layer with it."
            )
        for engine in (self.read_io, self.write_io):
            if code := engine.error():
                raise RuntimeError(f"HiSparse SSD I/O failed: {SSD_IO_ERRORS[code]}")
        self.step.add_(1)

        # Fixed shapes and no device sync: safe inside a captured decode step.
        reserve = self.free_reserve
        cached = self.frame_owner[:, self.num_open_frames :]
        in_use = cached >= 0
        age = torch.where(in_use, self.last_use[:, self.num_open_frames :], _INT32_MAX)
        _, order = torch.topk(age, reserve, dim=1, largest=False, sorted=True)
        deficit = (reserve - self.free_count).clamp(min=0)
        evict = (self._reserve_lanes[None, :] < deficit[:, None]) & in_use.gather(
            1, order
        )
        victims = order + self.num_open_frames

        owner = self.frame_owner.gather(1, victims)
        sink = self._frame_of_flat.numel() - 1
        frame_of_idx = (self._layer_frame_of_offset + owner).where(evict, sink)
        self._frame_of_flat.index_fill_(0, frame_of_idx.reshape(-1), -1)
        self.frame_owner.scatter_(1, victims, owner.where(~evict, -1))

        rank = evict.to(torch.int32).cumsum(1) - 1
        stack_pos = (self.free_count[:, None] + rank).where(evict, self.num_frames)
        self.free_frames.scatter_(1, stack_pos.long(), victims.to(torch.int32))
        self.free_count.add_(evict.sum(1, dtype=torch.int32))
        self._error_host.copy_(self.error, non_blocking=True)

    # ===== Write path =====

    def open_block_slot(self, *, req_pool_idx: int, pos: int) -> int:
        """Host slot, valid in every layer, of open-block token ``pos``."""
        block = pos // self.block_tokens
        frame = 2 * req_pool_idx + block % 2
        return frame * self.block_tokens + pos % self.block_tokens

    def open_block(self, *, req_pool_idx: int, block: int) -> None:
        """Point (req_pool_idx, block) at its open frame in every layer."""
        frame = 2 * req_pool_idx + block % 2
        if block >= 2:
            # The frame last held block - 2; it must be on SSD before reuse.
            event = self._write_events.pop((req_pool_idx, block - 2), None)
            if event is not None:
                device_module.current_stream().wait_event(event)
            # A prefilled block - 2 never used this frame and may map a cached one.
            previous = self.frame_of[:, req_pool_idx, block - 2]
            previous.masked_fill_(previous == frame, -1)
        self.frame_of[:, req_pool_idx, block] = frame

    def close_block(self, *, req_pool_idx: int, block: int) -> None:
        """Write a full open block of every layer to SSD."""
        frame = 2 * req_pool_idx + block % 2
        rows = self._write_rows(
            req_pool_idx=req_pool_idx,
            blocks=torch.tensor([block]),
            slot_starts=torch.tensor([frame * self.block_tokens]),
        )
        stream = self._write_stream
        stream.wait_stream(device_module.current_stream())
        with device_module.stream(stream):
            self._submit_writes(rows)
            event = device_module.Event()
            event.record(stream)
        self._write_events[(req_pool_idx, block)] = event

    def write_prompt(
        self,
        *,
        req_pool_idx: int,
        device_slots: torch.Tensor,
        backup: Callable[[torch.Tensor, torch.Tensor], None],
    ) -> None:
        """Write a prefilled request: full blocks to SSD, the tail to its open frame.

        ``backup(host_slots, device_slots)`` copies those tokens of every layer to
        host. The current stream waits until the blocks are on SSD.
        """
        bt = self.block_tokens
        prompt_len = device_slots.numel()
        full_blocks = prompt_len // bt
        stream = self._write_stream
        stream.wait_stream(device_module.current_stream())
        with device_module.stream(stream):
            for first in range(0, full_blocks, self.staging_frames):
                n = min(self.staging_frames, full_blocks - first)
                backup(
                    self._staging_slots[: n * bt],
                    device_slots[first * bt : (first + n) * bt],
                )
                self._submit_writes(
                    self._write_rows(
                        req_pool_idx=req_pool_idx,
                        blocks=torch.arange(first, first + n),
                        slot_starts=self.staging_slot_base + torch.arange(n) * bt,
                    )
                )
            if prompt_len > full_blocks * bt:
                self.open_block(req_pool_idx=req_pool_idx, block=full_blocks)
                tail_start = self.open_block_slot(
                    req_pool_idx=req_pool_idx, pos=full_blocks * bt
                )
                backup(
                    torch.arange(
                        tail_start,
                        tail_start + prompt_len - full_blocks * bt,
                        dtype=torch.int64,
                        device=self.device,
                    ),
                    device_slots[full_blocks * bt :],
                )
        device_slots.record_stream(stream)
        device_module.current_stream().wait_stream(stream)

    def _write_rows(
        self, *, req_pool_idx: int, blocks: torch.Tensor, slot_starts: torch.Tensor
    ) -> torch.Tensor:
        """Write requests, K then V of every layer, for each block whose
        first token sits at host slot ``slot_starts[i]``."""
        ext = req_pool_idx * self.max_blocks + blocks.long()
        layers = torch.arange(self.num_layers)
        file_off = (
            ((ext // self.num_files)[:, None] * self.num_layers + layers[None, :])
            * 2
            * self.block_bytes
        )
        file_off = torch.stack([file_off, file_off + self.block_bytes], dim=2)
        layer_addrs = torch.tensor(
            [self.host_k_addrs, self.host_v_addrs], dtype=torch.int64
        ).T
        host_addr = (
            layer_addrs[None, :, :]
            + (slot_starts.long() * self.item_size_bytes)[:, None, None]
        )
        word2 = (
            self.block_bytes | (IO_OP_WRITE << 32) | ((ext % self.num_files) << 48)
        )[:, None, None].expand_as(file_off)
        return torch.stack([file_off, host_addr, word2], dim=3).reshape(
            -1, IO_REQ_WORDS
        )

    def _submit_writes(self, rows: torch.Tensor) -> None:
        """Write ``rows`` and wait for them, in order on the current stream."""
        reqs = rows.pin_memory().to(self.device, non_blocking=True)
        count = (
            torch.tensor([rows.size(0)], dtype=torch.int32)
            .pin_memory()
            .to(self.device, non_blocking=True)
        )
        self.write_io.run(reqs, count)

    def synchronize(self) -> None:
        self._write_stream.synchronize()

    def release_request(self, *, req_pool_idx: int) -> None:
        """Return a finished request's cached frames to the free stacks."""
        device_module.current_stream().wait_stream(self._write_stream)
        self._write_events = {
            key: ev for key, ev in self._write_events.items() if key[0] != req_pool_idx
        }
        owner_req = self.frame_owner // self.max_blocks
        mine = (self.frame_owner >= 0) & (owner_req == req_pool_idx)
        mine[:, : self.num_open_frames] = False
        frames = torch.arange(self.num_frames, dtype=torch.int32, device=self.device)
        rank = mine.to(torch.int32).cumsum(1) - 1
        stack_pos = (self.free_count[:, None] + rank).where(mine, self.num_frames)
        self.free_frames.scatter_(
            1, stack_pos.long(), frames.expand(self.num_layers, -1)
        )
        self.free_count.add_(mine.sum(1, dtype=torch.int32))
        self.frame_owner.masked_fill_(mine, -1)
        self.frame_of[:, req_pool_idx, :] = -1
