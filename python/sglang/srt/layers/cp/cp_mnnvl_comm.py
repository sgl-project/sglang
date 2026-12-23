# SPDX-License-Identifier: Apache-2.0
"""Stream-safe single-tile MNNVL multicast communicator for Context Parallel AllGather.

Allocates one combined :class:`SymmetricBuffer` per CP group (64 MiB total) owned
directly by the :class:`GroupCoordinator` and released explicitly in
``GroupCoordinator.destroy()`` before ``destroy_process_group(cpu_group)``:
  - ``CP_MNNVL_CHANNEL_PRIMARY`` (24 MiB): primary forward stream (e.g. ``packed_meta``,
    small rank-major gathers, and breakable CUDA Graph capture/replay).
  - ``CP_MNNVL_CHANNEL_KV`` (24 MiB): ``dsa_cp_kv`` async KV gather side stream.
  - ``CP_MNNVL_CHANNEL_INDEXER`` (16 MiB): ``dsa_indexer`` key gather side stream.

Initialization is strictly collective across the CP group: all ranks vote on capability,
agree on one common ``num_blocks`` via ``MIN`` all-reduce, probe multicast support, and
vote on the real multicast mapping before enabling or closing the buffer. Runtime dispatch
depends only on rank-uniform attributes (initialized state, explicit role channel, shard
geometry, and single-tile capacity); local non-contiguity or 16B misalignment on ``src``
or ``dst`` is normalized locally via aligned staging so peers never diverge into different
collectives.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least
from sglang.kernels.ops.communication.cp_mnnvl_all_gather import (
    SUPPORTED_WORLD_SIZES,
    can_use_cp_mnnvl_interleave_geometry,
    cp_mnnvl_all_gather_interleave,
    cp_mnnvl_all_gather_rank_major,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    SymmetricBuffer,
    is_multicast_supported,
)

logger = logging.getLogger(__name__)

CP_MNNVL_CHANNEL_PRIMARY = 0
CP_MNNVL_CHANNEL_KV = 1
CP_MNNVL_CHANNEL_INDEXER = 2

_SEMAPHORE_BYTES = 128
_MAX_BLOCKS = 128
_CHANNEL_SLOT_BYTES = (
    24 * 1024 * 1024,  # CHANNEL_PRIMARY: 24 MiB (packed_meta 9.44 MB, small gathers)
    24 * 1024 * 1024,  # CHANNEL_KV: 24 MiB (kv_cache 18.87 MB on dsa_cp_kv)
    16 * 1024 * 1024,  # CHANNEL_INDEXER: 16 MiB (indexer_k FP8 4.33 MB / BF16 8.39 MB)
)
_MIN_MULTICAST_SM_MAJOR = 9
_OWNER_ATTR = "_cp_mnnvl_comm"


class _MnnvlChannelView:
    """View into one role-exclusive single-tile staging + semaphore slice."""

    __slots__ = (
        "rank",
        "world_size",
        "slot_bytes",
        "staging_buf",
        "staging_mc_ptr",
        "sem_buf",
        "sem_mc_ptr",
    )

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        slot_bytes: int,
        staging_buf: torch.Tensor,
        staging_mc_ptr: int,
        sem_buf: torch.Tensor,
        sem_mc_ptr: int,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.slot_bytes = slot_bytes
        self.staging_buf = staging_buf
        self.staging_mc_ptr = staging_mc_ptr
        self.sem_buf = sem_buf
        self.sem_mc_ptr = sem_mc_ptr


class _CpMnnvlCommState:
    def __init__(self, group_coord) -> None:
        self.world_size: int = int(group_coord.world_size)
        self.rank: int = int(group_coord.rank_in_group)
        self.cpu_group: dist.ProcessGroup = group_coord.cpu_group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.supported: bool = False
        self._buf: Optional[SymmetricBuffer] = None
        self._channels: tuple[_MnnvlChannelView, ...] = ()
        self._num_blocks: int = 0

        local_blocks = 0
        if self.world_size in SUPPORTED_WORLD_SIZES and is_cuda_sm_at_least(
            _MIN_MULTICAST_SM_MAJOR, self.device
        ):
            local_blocks = min(_MAX_BLOCKS, max(1, int(current_arch().num_sms)))

        # Step 1: Collective vote on capability and common launch width.
        vote = torch.tensor([local_blocks], dtype=torch.int32)
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.cpu_group)
        agreed_blocks = int(vote.item())
        if agreed_blocks <= 0:
            return

        # Step 2: Collective multicast support probe across all ranks.
        if not is_multicast_supported(self.cpu_group, self.device):
            return

        # Step 3: Allocate real 64 MiB SymmetricBuffer and vote on multicast mapping.
        sem_bytes = _MAX_BLOCKS * _SEMAPHORE_BYTES
        total_bytes = sum(slot + sem_bytes for slot in _CHANNEL_SLOT_BYTES)
        buf = SymmetricBuffer(self.cpu_group, self.device, total_bytes)
        mapping_ok = torch.tensor([1 if buf.multicast_ptr else 0], dtype=torch.int32)
        dist.all_reduce(mapping_ok, op=dist.ReduceOp.MIN, group=self.cpu_group)
        if int(mapping_ok.item()) == 0:
            buf.close()
            if self.rank == 0:
                logger.warning(
                    "CP MNNVL multicast AllGather disabled on rank %d: "
                    "multicast mapping unavailable on one or more ranks.",
                    self.rank,
                )
            return

        self._buf = buf
        self._num_blocks = agreed_blocks
        slab = buf.slabs[self.rank]
        mc_base = int(buf.multicast_ptr)

        channels = []
        offset = 0
        for slot_bytes in _CHANNEL_SLOT_BYTES:
            st_off = offset
            sem_off = st_off + slot_bytes
            offset = sem_off + sem_bytes
            channels.append(
                _MnnvlChannelView(
                    rank=self.rank,
                    world_size=self.world_size,
                    slot_bytes=slot_bytes,
                    staging_buf=slab[st_off : st_off + slot_bytes],
                    staging_mc_ptr=mc_base + st_off,
                    sem_buf=slab[sem_off : sem_off + sem_bytes],
                    sem_mc_ptr=mc_base + sem_off,
                )
            )
        self._channels = tuple(channels)
        self.supported = True
        if self.rank == 0:
            logger.info(
                "CP MNNVL multicast AllGather initialized "
                "(world_size=%d, num_blocks=%d, slots_mib=%s).",
                self.world_size,
                self._num_blocks,
                tuple(b // (1024 * 1024) for b in _CHANNEL_SLOT_BYTES),
            )

    def close(self) -> None:
        self.supported = False
        self._channels = ()
        if self._buf is not None:
            buf = self._buf
            self._buf = None
            buf.close()

    def get_channel(self, channel: int) -> Optional[_MnnvlChannelView]:
        if not self.supported or not (0 <= channel < len(self._channels)):
            return None
        return self._channels[channel]

    @property
    def num_blocks(self) -> int:
        return self._num_blocks


def _is_valid_group_coord(group_coord) -> bool:
    if group_coord is None:
        return False
    world_size = getattr(group_coord, "world_size", 0)
    if not isinstance(world_size, int) or world_size not in SUPPORTED_WORLD_SIZES:
        return False
    cpu_group = getattr(group_coord, "cpu_group", None)
    if not isinstance(cpu_group, dist.ProcessGroup):
        return False
    rank_in_group = getattr(group_coord, "rank_in_group", None)
    return isinstance(rank_in_group, int) and 0 <= rank_in_group < world_size


def _get_initialized_state(group_coord) -> Optional[_CpMnnvlCommState]:
    state = getattr(group_coord, _OWNER_ATTR, None)
    if isinstance(state, _CpMnnvlCommState) and state.supported:
        return state
    return None


def ensure_cp_mnnvl_comm_ready(group_coord) -> bool:
    """Collectively initialize MNNVL multicast buffers on ``group_coord`` before capture."""
    if not _is_valid_group_coord(group_coord):
        return False
    existing = getattr(group_coord, _OWNER_ATTR, None)
    if isinstance(existing, _CpMnnvlCommState):
        return existing.supported
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "ensure_cp_mnnvl_comm_ready() must run collectively before CUDA graph capture."
        )
    state = _CpMnnvlCommState(group_coord)
    setattr(group_coord, _OWNER_ATTR, state)
    return state.supported


def initialize_cp_mnnvl_comm() -> bool:
    """Initialize the MNNVL CP AllGather comm once during parallel runtime bootstrap."""
    from sglang.srt.layers.cp.base import (
        ContextParallelStrategyKind,
        get_cp_strategy_kind,
    )
    from sglang.srt.runtime_context import get_parallel

    if get_cp_strategy_kind() != ContextParallelStrategyKind.INTERLEAVE:
        return False
    cp_group = get_parallel().attn_cp_group
    if cp_group is None:
        return False
    return ensure_cp_mnnvl_comm_ready(cp_group)


def destroy_cp_mnnvl_comm(group_coord) -> None:
    """Explicitly release MNNVL buffers collectively before ``destroy_process_group``."""
    state = getattr(group_coord, _OWNER_ATTR, None)
    if isinstance(state, _CpMnnvlCommState):
        setattr(group_coord, _OWNER_ATTR, None)
        state.close()


def _ensure_aligned_16b_contiguous_src(src: torch.Tensor) -> torch.Tensor:
    src_c = src if src.is_contiguous() else src.contiguous()
    if (src_c.data_ptr() % 16) != 0:
        src_c = src_c.clone()
    return src_c


def try_cp_mnnvl_all_gather_rank_major(
    group_coord,
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    channel: int = CP_MNNVL_CHANNEL_PRIMARY,
) -> bool:
    """Attempt single-tile MNNVL multicast AllGather into rank-major ``dst``.

    Dispatch uses only rank-uniform predicates (initialized state, explicit role channel,
    shard geometry, and single-tile capacity) so peers never diverge into different
    collectives. Local misalignment or non-contiguity on ``src``/``dst`` is staged
    locally without falling back to NCCL.
    """
    if not src.is_cuda or not dst.is_cuda:
        return False
    if not _is_valid_group_coord(group_coord):
        return False
    state = _get_initialized_state(group_coord)
    if state is None:
        return False
    ch = state.get_channel(channel)
    if ch is None:
        return False

    shard_bytes = src.nbytes
    total_bytes = shard_bytes * ch.world_size
    if (
        shard_bytes <= 0
        or (shard_bytes % 16) != 0
        or dst.nbytes != total_bytes
        or total_bytes > ch.slot_bytes
    ):
        return False

    if src.device != state.device or dst.device != state.device:
        raise ValueError(
            f"CP MNNVL AllGather on rank {state.rank} expected device {state.device}, "
            f"got src={src.device}, dst={dst.device}"
        )

    src_c = _ensure_aligned_16b_contiguous_src(src)
    needs_dst_stage = (not dst.is_contiguous()) or ((dst.data_ptr() % 16) != 0)
    run_dst = dst.new_empty(dst.shape) if needs_dst_stage else dst

    cp_mnnvl_all_gather_rank_major(
        src_c,
        run_dst,
        staging_buf=ch.staging_buf,
        staging_mc_ptr=ch.staging_mc_ptr,
        sem_buf=ch.sem_buf,
        sem_mc_ptr=ch.sem_mc_ptr,
        rank=ch.rank,
        world_size=ch.world_size,
        num_blocks=state.num_blocks,
    )
    if needs_dst_stage:
        dst.copy_(run_dst)
    return True


def try_cp_mnnvl_all_gather_interleave(
    group_coord,
    src: torch.Tensor,
    *,
    channel: int = CP_MNNVL_CHANNEL_PRIMARY,
) -> Optional[torch.Tensor]:
    """Attempt fused single-tile MNNVL multicast AllGather + interleave-rows.

    Returns the interleaved output tensor ``[world_size * src.shape[0], *src.shape[1:]]``
    on success, or None if all ranks should uniformly fall back to NCCL + interleave_rows.
    """
    if not src.is_cuda or src.dim() < 1:
        return None
    if not _is_valid_group_coord(group_coord):
        return None
    state = _get_initialized_state(group_coord)
    if state is None:
        return None
    ch = state.get_channel(channel)
    if ch is None:
        return None

    local_rows = int(src.shape[0])
    if local_rows <= 0:
        return None
    shard_bytes = src.nbytes
    if (shard_bytes % local_rows) != 0:
        return None
    row_bytes = shard_bytes // local_rows
    total_bytes = shard_bytes * ch.world_size
    if (
        (shard_bytes % 16) != 0
        or total_bytes > ch.slot_bytes
        or not can_use_cp_mnnvl_interleave_geometry(local_rows, row_bytes)
    ):
        return None

    if src.device != state.device:
        raise ValueError(
            f"CP MNNVL AllGather on rank {state.rank} expected device {state.device}, "
            f"got src={src.device}"
        )

    src_c = _ensure_aligned_16b_contiguous_src(src)
    out = src_c.new_empty((local_rows * ch.world_size, *src_c.shape[1:]))
    cp_mnnvl_all_gather_interleave(
        src_c,
        out,
        staging_buf=ch.staging_buf,
        staging_mc_ptr=ch.staging_mc_ptr,
        sem_buf=ch.sem_buf,
        sem_mc_ptr=ch.sem_mc_ptr,
        rank=ch.rank,
        world_size=ch.world_size,
        local_rows=local_rows,
        row_bytes=row_bytes,
        num_blocks=state.num_blocks,
    )
    return out
