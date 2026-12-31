# SPDX-License-Identifier: Apache-2.0
"""Copy-engine transport for N-rank Ulysses all-to-all on one host.

The two-rank ``ipc_a2a`` design widened to every peer: each rank maps the
peers' staging buffers into its own device context and writes its chunk for a
peer straight into that peer's buffer. A contiguous device-to-device copy runs
on the copy engine, so the exchange takes no SMs from the kernels around it --
NCCL's all-to-all is an SM kernel, and next to a full-occupancy attention it
slows that attention by more than the exchange costs.

Per peer, a sequence counter published after the copy orders the data before
the flag, and the receiver spins on that peer's entry. The plain exchange's
double-buffered slots alternate per call; a slot is only rewritten two calls
later, after a spin on every peer, and each peer publishes that call only after
it has consumed the slot in stream order. The pipelined attention needs one set
of slots (see ``_PipelinePool``).
"""

import dataclasses
import functools
import logging
import math
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.ipc_a2a import load_ipc_a2a_sync
from sglang.kernels.ops.diffusion import copy_head_groups, prebuild_copy_head_groups
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
    _Unsupported,
    ipc_shareable_zeros,
)
from sglang.multimodal_gen.runtime.distributed.rank_wire import (
    export_peer_tensor,
    open_peer_tensor,
)
from sglang.srt.utils.media_collectives import gather_values

logger = logging.getLogger(__name__)

# Group counts tried, in order, when the caller leaves the choice to the
# transport: MiniMax-H3's 56 heads give 28, 14 and 7 per rank at Ulysses 2, 4
# and 8, and 7 groups divide all three; Wan's 40 and 12 heads need 5 and 3.
_AUTO_PIPELINE_GROUPS = (7, 6, 5, 4, 3, 2)
# Each group's attention call must fill this many waves of 128-row tiles: below
# it the call's tail costs more than the overlap saves (cuDNN SDPA on B300 runs
# Wan 1.3B at Ulysses 4 in three one-head groups, 1.7 waves, 44% slower than
# sequentially). The groups attend on their own streams, so one call's tail
# overlaps the next: MiniMax-H3 at Ulysses 4 runs 7 two-head groups (3.5 waves
# at 1280x704, 3.9 at 1344x768) faster than 2, under FA4 and cuDNN alike, and
# at Ulysses 8 on H200 7 one-head groups (2.2 waves) beat the sequential
# exchange.
_MIN_GROUP_WAVES = 2
# Over PCIe, hiding the slower exchange pays for a heavier attention tail;
# measured on RTX PRO 6000 PCIe, where splits below one wave regress.
_PCIE_MIN_GROUP_WAVES = 1
# plain exchange, bytes per rank from which the copy engine is no slower than
# NCCL on B300 (0.77x of its time at 3 ranks; even at 4, 0.85x by twice that):
# below, 30 us per peer loses to NCCL's one kernel. Pairs have ipc_a2a; larger
# groups are not measured
_AUTO_PLAIN_MIN_BYTES = {3: 48 << 20, 4: 128 << 20}
# A pool that grows takes this much more than the call needs: every regrowth
# re-shares the buffers over IPC (0.38 s of cudaIpcOpenMemHandle on 8 x B300),
# and requests differ by a few percent.
_POOL_HEADROOM = 1.25
# How long a rank waits for its peers' probe writes before giving up on the
# transport; a delivered write lands in microseconds, the value is arbitrary.
_PEER_WRITE_TIMEOUT_S = 5.0
_PEER_WRITE_PROBE = 0x5EED

# What an expired in-kernel peer wait leaves in the transport's timeout word:
# the code of its site, plus the peer it waited for where the wait knows it,
# the first expiry winning. The plain exchange's spin_wait stores
# TIMEOUT_EXCHANGE without the peer (kSpinWaitTimeout in ipc_a2a.cuh).
TIMEOUT_EXCHANGE = 400
TIMEOUT_PIPELINE_INPUT = 500
TIMEOUT_PIPELINE_OUTPUT = 600
_TIMEOUT_SITES = (
    # (code of peer 0, the path, its switch)
    (TIMEOUT_EXCHANGE, "copy-engine all-to-all", "SGLANG_DIFFUSION_IPC_A2A_MULTI=0"),
    (
        TIMEOUT_PIPELINE_INPUT,
        "head-group pipeline (input rows)",
        "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0",
    ),
    (
        TIMEOUT_PIPELINE_OUTPUT,
        "head-group pipeline (output rows)",
        "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0",
    ),
)


class IpcPeerTimeoutError(RuntimeError):
    """An in-kernel peer wait of the copy-engine transport expired: the request
    computed on incomplete data, and what the peers hold is unknown, so the
    server must be restarted (the HTTP server turns unhealthy with this)."""


class IpcTransferError(IpcPeerTimeoutError):
    """An in-flight failure that peers cannot collectively recover from."""

    @classmethod
    def caused(cls, error: BaseException) -> bool:
        seen = set()
        while error is not None and id(error) not in seen:
            if isinstance(error, cls):
                return True
            seen.add(id(error))
            error = error.__cause__ or error.__context__
        return False


def describe_peer_timeouts(codes: list[int], ranks: list[int], budget_s: float) -> str:
    """The error for timeout words ``codes`` of the group members with global
    ranks ``ranks`` (0: that member's waits all completed)."""
    waits: dict[tuple[str, str], list[int]] = {}
    switches = []
    for rank, code in zip(ranks, codes):
        if code == 0:
            continue
        base, path, switch = max(site for site in _TIMEOUT_SITES if site[0] <= code)
        peer = "a peer" if base == TIMEOUT_EXCHANGE else f"rank {ranks[code - base]}"
        waits.setdefault((path, peer), []).append(rank)
        if switch not in switches:
            switches.append(switch)
    listed = "; ".join(
        f"rank{'s' if len(who) > 1 else ''} {', '.join(map(str, who))} waited for "
        f"{peer} in the {path}"
        for (path, peer), who in waits.items()
    )
    return (
        f"Ulysses IPC peer wait timed out after {budget_s:g} s: {listed}. The request "
        "ran on incomplete data and was failed; the transport state is unknown, so "
        "restart the server's process group. Raise SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS "
        "if a rank can legitimately stall that long, or turn the path off with "
        f"{' '.join(switches)}."
    )


@functools.lru_cache(maxsize=None)
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.lru_cache(maxsize=None)
def _device_capability(device: int) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability(device))


# On SM100 (B200, 148 SMs), cuDNN SDPA runs 2-CTA cga2x1x1 kernels and
# FlashInfer cute-dsl beats cuDNN for H >= 4 while regressing for H < 4.
# Measured 4xB200 H3 (14 local heads) is 0.25s faster at 3 groups (4, 5, 5) than
# 2 groups (7, 7) by shrinking exposed first/last A2A while keeping every group
# at >= 4 heads. At world == 2 with high local head counts (>= 24, e.g. 2xB200
# MiniMax-H3 with 28 local heads), a single NVLink peer transfer (~0.45 ms) is
# fully hidden behind 2 larger serialized FMHA groups while avoiding extra FMHA
# waves, per-group QKNorm+RoPE launches, and inter-rank wait stalls: measured
# 2xB200 H3 shows 2 groups (14, 14) beats 3 groups (9, 10, 9), 4 groups
# (7, 7, 7, 7), and sequential (0 groups) with bit-exact outputs. Other
# local_heads >= 8 cases keep up to 4 groups with >= 4 heads/group (e.g.
# 20 -> (5,5,5,5), 14 -> (4,5,5), 10 -> (5,5), 8 -> (4,4)); local_heads < 8
# rescues small/prime counts with up to 3 groups of >= 2 heads (e.g.
# 7 -> (2,3,2), 5 -> (2,3), 4 -> (2,2)). Explicit
# SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS still tests any count in [2, local_kv_heads].
_SM100_WORLD2_MAX_AUTO_PIPELINE_GROUPS = 2
_SM100_WORLD2_TWO_GROUP_MIN_HEADS = 24
_SM100_MAX_AUTO_PIPELINE_GROUPS = 4
_SM100_MIN_GROUP_HEADS = 4
_SM100_SMALL_HEAD_MAX_GROUPS = 3
_SM100_SMALL_HEAD_MIN_HEADS = 2


def _serialize_group_attention() -> bool:
    override = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN
    if override is not None:
        return override
    if not torch.cuda.is_available():
        return False
    return _device_capability(torch.cuda.current_device()) == (10, 0)


@dataclass(frozen=True)
class _PipelinePlan:
    """Rows and heads of one pipelined attention call.

    Each part (q, k, v) is a ``[batch, s_local, heads, head_dim]`` sequence
    shard plus ``replicated`` rows that every rank holds and that stay out of
    the exchange (text tokens), attended before the gathered sequence when
    ``replicated_first`` and after it otherwise. A receive slot holds one part
    of one head group as attention reads it: its replicated rows and every
    rank's shard in rank order. The output keeps q's rows in this rank's
    layout: its replicated rows and this rank's shard.
    """

    batch: int
    s_local: int
    heads: tuple[int, int, int]
    head_dim: int
    replicated: tuple[int, int, int]
    replicated_first: bool
    world: int
    groups: int
    # Per-group query head counts when non-uniform (e.g. (2, 3, 2) for 7
    # heads/rank on 8xB200); empty means uniform ``heads[part] // (world * groups)``.
    group_sizes: tuple[int, ...] = ()
    # Per-rank sequence shard lengths when ranks hold uneven counts (e.g.
    # sharded text tokens whose count is not divisible by ``world``); empty
    # means every rank holds ``s_local`` rows. When non-empty, ``s_local`` is
    # ``max(seq_lens)`` so pool sizing and cache keys stay identical on all ranks.
    seq_lens: tuple[int, ...] = ()

    @property
    def is_uniform(self) -> bool:
        return not self.group_sizes or len(set(self.group_sizes)) == 1

    @property
    def kv_shared(self) -> bool:
        """True when multiple query groups share a local KV head (e.g. GQA
        with H_q=64, H_kv=8 at world=8 -> 8 Q / 1 KV per rank)."""
        return self.heads[1] < self.heads[0] and self.groups > self.local_heads(1)

    def local_heads(self, part: int) -> int:
        return self.heads[part] // self.world

    def group_kv_range(self, group: int) -> tuple[int, int]:
        """``(kv_start, kv_count)`` within one rank's local KV heads needed by
        query group ``group``."""
        if self.heads[1] == self.heads[0]:
            return self.group_head_offset(0, group), self.group_heads(0, group)
        ratio = self.heads[0] // self.heads[1]
        q0 = self.group_head_offset(0, group)
        q1 = q0 + self.group_heads(0, group)
        kv0 = q0 // ratio
        kv1 = (q1 - 1) // ratio + 1
        return kv0, kv1 - kv0

    def kv_exchange_groups(self) -> tuple[tuple[int, int, int], ...]:
        """Unique ``(kv_start, kv_count, first_q_group)`` spans exchanged for
        K and V, ordered by first consuming query group."""
        seen: dict[tuple[int, int], int] = {}
        spans: list[tuple[int, int, int]] = []
        for g in range(self.groups):
            key = self.group_kv_range(g)
            if key not in seen:
                seen[key] = len(spans)
                spans.append((key[0], key[1], g))
        return tuple(spans)

    def group_kv_slot(self, group: int) -> int:
        """Index into ``kv_exchange_groups()`` serving query group ``group``."""
        target = self.group_kv_range(group)
        for idx, (kv0, kvc, _) in enumerate(self.kv_exchange_groups()):
            if (kv0, kvc) == target:
                return idx
        raise ValueError(f"no KV exchange slot for group {group}")

    def part_group_sizes(self, part: int) -> tuple[int, ...]:
        """Number of heads in each group for ``part`` (0=q, 1=k, 2=v)."""
        if not self.group_sizes:
            if part > 0 and self.kv_shared:
                return tuple(self.group_kv_range(g)[1] for g in range(self.groups))
            gh = self.heads[part] // (self.world * self.groups)
            return (gh,) * self.groups
        if self.heads[part] == self.heads[0]:
            return self.group_sizes
        if self.kv_shared:
            return tuple(self.group_kv_range(g)[1] for g in range(self.groups))
        ratio = self.heads[0] // self.heads[part]
        return tuple(size // ratio for size in self.group_sizes)

    def group_heads(self, part: int, group: int | None = None) -> int:
        sizes = self.part_group_sizes(part)
        if group is None:
            if not self.is_uniform:
                raise ValueError(
                    f"group index required for non-uniform plan {self.group_sizes}"
                )
            return sizes[0]
        return sizes[group]

    def group_head_offset(self, part: int, group: int) -> int:
        """Head offset of ``group`` within one rank's local heads of ``part``."""
        if not self.group_sizes:
            return group * (self.heads[part] // (self.world * self.groups))
        return sum(self.part_group_sizes(part)[:group])

    def rank_rows(self, rank: int) -> int:
        return self.seq_lens[rank] if self.seq_lens else self.s_local

    def total_shard_rows(self) -> int:
        return sum(self.seq_lens) if self.seq_lens else self.world * self.s_local

    def rows(self, part: int) -> int:
        return self.replicated[part] + self.total_shard_rows()

    def shard_row(self, part: int, rank: int) -> int:
        offset = sum(self.seq_lens[:rank]) if self.seq_lens else rank * self.s_local
        return (self.replicated[part] if self.replicated_first else 0) + offset

    def replicated_row(self, part: int) -> int:
        return 0 if self.replicated_first else self.total_shard_rows()

    def out_rows_for(self, rank: int) -> int:
        return self.replicated[0] + self.rank_rows(rank)

    @property
    def out_rows(self) -> int:
        return self.replicated[0] + self.s_local

    @property
    def out_shard_row(self) -> int:
        return self.replicated[0] if self.replicated_first else 0

    @property
    def out_replicated_row(self) -> int:
        return 0 if self.replicated_first else self.s_local

    def slot_numel(self, part: int, group: int | None = None) -> int:
        return (
            self.batch * self.rows(part) * self.group_heads(part, group) * self.head_dim
        )

    def out_block_numel(self, group: int | None = None) -> int:
        return self.batch * self.out_rows * self.group_heads(0, group) * self.head_dim


def _balanced_head_partition(total: int, groups: int) -> tuple[int, ...]:
    """Partition ``total`` heads into ``groups`` (>= 2) sizes differing by at
    most 1, placing extra heads in interior groups first (and last before first
    if ``rem == groups - 1``) so group 0 stays smallest and attention launches
    after the smallest possible input transfer."""
    base, rem = divmod(total, groups)
    sizes = [base] * groups
    if rem == 0:
        return tuple(sizes)
    middle = list(range(1, groups - 1))
    center = (groups - 1) / 2.0
    middle.sort(key=lambda idx: (abs(idx - center), idx))
    order = middle + [groups - 1, 0]
    for idx in order[:rem]:
        sizes[idx] += 1
    return tuple(sizes)


def _partition_shared_kv_q_groups(
    hq_local: int, hk_local: int, groups: int
) -> tuple[int, ...]:
    """Partition ``hq_local`` query heads into ``groups`` (> ``hk_local``)
    sub-groups such that no query group straddles a KV head boundary."""
    if (
        hk_local <= 0
        or hq_local % hk_local != 0
        or groups <= hk_local
        or groups > hq_local
    ):
        return ()
    ratio = hq_local // hk_local
    if hk_local == 1:
        return _balanced_head_partition(hq_local, groups)
    sub_counts = tuple(reversed(_balanced_head_partition(groups, hk_local)))
    sizes: list[int] = []
    for sub in sub_counts:
        if sub > ratio:
            return ()
        if sub == 1:
            sizes.append(ratio)
        else:
            sizes.extend(_balanced_head_partition(ratio, sub))
    return tuple(sizes)


def _explicit_pipeline_group_sizes(
    plan: _PipelinePlan, groups: int, *, allow_shared_kv: bool = False
) -> tuple[int, ...]:
    """Per-group query head counts for an explicit ``groups >= 2``, or ``()``
    when the request cannot be partitioned cleanly."""
    if groups < 2 or plan.world <= 0 or any(h % plan.world != 0 for h in plan.heads):
        return ()
    split = plan.world * groups
    if all(h % split == 0 for h in plan.heads):
        return (plan.heads[0] // split,) * groups
    hq_local = plan.heads[0] // plan.world
    hk_local = plan.heads[1] // plan.world
    hv_local = plan.heads[2] // plan.world
    if hk_local != hv_local or hk_local <= 0 or hq_local % hk_local != 0:
        return ()
    if groups <= hk_local:
        ratio = hq_local // hk_local
        kv_sizes = _balanced_head_partition(hk_local, groups)
        return tuple(size * ratio for size in kv_sizes)
    if allow_shared_kv and groups <= hq_local:
        return _partition_shared_kv_q_groups(hq_local, hk_local, groups)
    return ()


_UNSET = object()


def _auto_pipeline_group_sizes(
    plan: _PipelinePlan,
    *,
    min_waves: int = _MIN_GROUP_WAVES,
    sm_count: int | None = None,
    capability: tuple[int, int] | None | object = _UNSET,
) -> tuple[int, ...]:
    """Per-group query head counts whose calls each fill at least
    ``min_waves`` waves of 128-row tiles, or ``()`` for none.

    On SM100 (B200): at ``world == 2`` with ``local_heads >= 24`` (e.g. 28 ->
    ``(14,14)``), caps at 2 groups since a single NVLink peer transfer is
    hidden behind two larger serialized FMHA groups; for other
    ``local_heads >= 8`` cases, chooses ``min(4, ...)`` groups subject to both
    ``>= 4`` query heads per group (hitting FlashInfer cute-dsl and avoiding
    cga2x1x1 contention) and the wave floor (e.g. 20 -> ``(5,5,5,5)``,
    14 -> ``(4,5,5)``, 10 -> ``(5,5)``, 8 -> ``(4,4)``);
    when ``local_heads < 8``, rescues prime/small counts with up to 3 groups of
    ``>= 2`` heads (e.g. 7 -> ``(2,3,2)``, 5 -> ``(2,3)``).

    On other GPUs (SM80/SM90/SM103): prefers the largest uniform group count in
    ``_AUTO_PIPELINE_GROUPS`` meeting the wave floor, falling back to a balanced
    non-uniform partition when no uniform split fits.
    """
    if plan.world <= 0 or any(h % plan.world != 0 for h in plan.heads):
        return ()
    tiles = plan.batch * -(-plan.rows(0) // 128)
    if tiles <= 0:
        return ()
    if sm_count is None or capability is _UNSET:
        dev = torch.cuda.current_device()
        if sm_count is None:
            sm_count = _sm_count(dev)
        if capability is _UNSET:
            capability = _device_capability(dev)
    if sm_count <= 0:
        return ()
    floor = min_waves * sm_count
    hq_local = plan.heads[0] // plan.world
    hk_local = plan.heads[1] // plan.world
    hv_local = plan.heads[2] // plan.world
    if capability == (10, 0):
        if hk_local != hv_local or hk_local <= 0 or hq_local % hk_local != 0:
            return ()
        ratio = hq_local // hk_local
        min_q_wave = -(-floor // tiles)
        if hq_local >= 2 * _SM100_MIN_GROUP_HEADS:
            min_q_heads = max(_SM100_MIN_GROUP_HEADS, min_q_wave)
            cap = _SM100_MAX_AUTO_PIPELINE_GROUPS
        else:
            min_q_heads = max(_SM100_SMALL_HEAD_MIN_HEADS, min_q_wave)
            cap = _SM100_SMALL_HEAD_MAX_GROUPS
        if plan.world == 2 and hq_local >= _SM100_WORLD2_TWO_GROUP_MIN_HEADS:
            cap = min(cap, _SM100_WORLD2_MAX_AUTO_PIPELINE_GROUPS)
        min_kv_heads = -(-min_q_heads // ratio)
        n_groups = min(cap, hk_local // min_kv_heads)
        if n_groups < 2:
            return ()
        kv_sizes = _balanced_head_partition(hk_local, n_groups)
        return tuple(size * ratio for size in kv_sizes)
    for n in _AUTO_PIPELINE_GROUPS:
        split = plan.world * n
        if (
            all(h % split == 0 for h in plan.heads)
            and plan.heads[0] // split * tiles >= floor
        ):
            return (plan.heads[0] // split,) * n
    if hk_local != hv_local or hk_local <= 0 or hq_local % hk_local != 0:
        return ()
    ratio = hq_local // hk_local
    min_q_heads = -(-floor // tiles)
    min_kv_heads = -(-min_q_heads // ratio)
    max_groups = min(max(_AUTO_PIPELINE_GROUPS), hk_local // min_kv_heads)
    if max_groups < 2:
        return ()
    kv_sizes = _balanced_head_partition(hk_local, max_groups)
    return tuple(size * ratio for size in kv_sizes)


def _auto_pipeline_groups(plan: _PipelinePlan) -> int:
    """The most head groups whose calls still fill the GPU, or 0 for none."""
    return len(_auto_pipeline_group_sizes(plan))


def _local_min_waves(devices: list[int]) -> int:
    """Propose one wave only for a confirmed non-NVLink pair."""
    try:
        from sglang.multimodal_gen.runtime.platforms.cuda import (
            device_id_to_physical_device_id,
            query_nvlink_connected,
        )

        physical_devices = sorted(device_id_to_physical_device_id(d) for d in devices)
        if any(
            query_nvlink_connected(a, b) is False
            for a, b in combinations(physical_devices, 2)
        ):
            return _PCIE_MIN_GROUP_WAVES
    except Exception as e:
        # An unavailable topology must not disable a verified IPC transport.
        logger.info(
            "Ulysses pipeline topology lookup unavailable (%s); keeping %d-wave floor",
            e,
            _MIN_GROUP_WAVES,
        )
    return _MIN_GROUP_WAVES


def _local_device_profile(
    device: int,
) -> tuple[int | None, tuple[int, int] | None]:
    """Local ``(sm_count, capability)`` used for auto head-group planning."""
    try:
        sm_count = _sm_count(device)
    except (AssertionError, RuntimeError):
        return (None, None)
    return (sm_count, _device_capability(device))


def _aggregate_device_profiles(
    profiles: list[tuple[int | None, tuple[int, int] | None]],
) -> tuple[int, tuple[int, int] | None] | None:
    """Combine per-rank device profiles into one group-wide planning profile."""
    sms = [sm for sm, _ in profiles if sm is not None]
    if len(sms) != len(profiles) or not sms:
        return None
    sm_count = max(sms)
    caps = [cap for _, cap in profiles]
    if (10, 0) in caps:
        capability = (10, 0)
    elif len(set(caps)) == 1:
        capability = caps[0]
    else:
        capability = None
    return (sm_count, capability)


def _member_devices_and_profile(
    group, device: int
) -> tuple[list[int], tuple[int, tuple[int, int] | None] | None]:
    """Local CUDA ordinal of every member of a same-host group, plus the
    group-agreed ``(sm_count, capability)`` profile for auto head-group
    planning gathered in the same collective."""
    world_size = dist.get_world_size(group=group)
    members: list = [None] * world_size
    gather_values(
        members,
        (socket.gethostname(), device, _local_device_profile(device)),
        group=group,
    )
    if len({host for host, _, _ in members}) != 1:
        raise _Unsupported("requires every Ulysses rank on the same host")
    devices = [dev for _, dev, _ in members]
    if len(set(devices)) != world_size:
        raise _Unsupported(f"Ulysses ranks share CUDA devices {devices}")
    profile = _aggregate_device_profiles([prof for _, _, prof in members])
    return devices, profile


def _member_devices(group, device: int) -> list[int]:
    """Local CUDA ordinal of every member of a same-host group."""
    devices, _ = _member_devices_and_profile(group, device)
    return devices


_CU_MEMORYTYPE_DEVICE = 2


def _memcpy2d_struct():
    import ctypes

    class Memcpy2D(ctypes.Structure):  # CUDA_MEMCPY2D
        _fields_ = [
            ("srcXInBytes", ctypes.c_size_t),
            ("srcY", ctypes.c_size_t),
            ("srcMemoryType", ctypes.c_int),
            ("srcHost", ctypes.c_void_p),
            ("srcDevice", ctypes.c_uint64),
            ("srcArray", ctypes.c_void_p),
            ("srcPitch", ctypes.c_size_t),
            ("dstXInBytes", ctypes.c_size_t),
            ("dstY", ctypes.c_size_t),
            ("dstMemoryType", ctypes.c_int),
            ("dstHost", ctypes.c_void_p),
            ("dstDevice", ctypes.c_uint64),
            ("dstArray", ctypes.c_void_p),
            ("dstPitch", ctypes.c_size_t),
            ("WidthInBytes", ctypes.c_size_t),
            ("Height", ctypes.c_size_t),
        ]

    return Memcpy2D


_Memcpy2D = _memcpy2d_struct()


class _StreamMemOps:
    """Front-end signal and wait (cuStreamWriteValue32 / cuStreamWaitValue32).

    Neither holds an SM, so a wait queued next to a persistent attention kernel
    costs it nothing (a spin kernel would pin an SM and push an attention CTA
    into the tail), and a signal queued behind a copy lands when the copy
    retires instead of when an SM frees up.
    """

    def __init__(self):
        import ctypes

        cuda = ctypes.CDLL("libcuda.so.1")
        args = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self._write = cuda.cuStreamWriteValue32_v2
        self._wait = cuda.cuStreamWaitValue32_v2
        for fn in (self._write, self._wait):
            fn.argtypes = args
            fn.restype = ctypes.c_int
        self._copy2d = cuda.cuMemcpy2DAsync_v2
        self._copy2d.argtypes = [ctypes.POINTER(_Memcpy2D), ctypes.c_void_p]
        self._copy2d.restype = ctypes.c_int
        # drivers can disable stream memory operations; find out here, inside
        # the group's agreed initialization, rather than mid-forward
        flag = torch.zeros(1, dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        try:
            self.write(stream, flag, 1)
            self.wait(stream, flag, 1)
        except RuntimeError as e:
            raise _Unsupported(f"stream memory operations unavailable ({e})") from e
        stream.synchronize()

    def write(self, stream, flag: torch.Tensor | int, value: int) -> None:
        # default flags fence the stream's earlier writes (the copies) first
        ptr = flag if isinstance(flag, int) else flag.data_ptr()
        rc = self._write(stream.cuda_stream, ptr, value & 0xFFFFFFFF, 0)
        if rc:
            raise RuntimeError(f"cuStreamWriteValue32 failed with CUresult {rc}")

    def wait(self, stream, flag: torch.Tensor | int, value: int) -> None:
        # CU_STREAM_WAIT_VALUE_GEQ compares cyclically, so counters may wrap
        ptr = flag if isinstance(flag, int) else flag.data_ptr()
        rc = self._wait(stream.cuda_stream, ptr, value & 0xFFFFFFFF, 0)
        if rc:
            raise RuntimeError(f"cuStreamWaitValue32 failed with CUresult {rc}")

    def copy2d(
        self,
        stream,
        dst: int,
        dst_pitch: int,
        src: int,
        src_pitch: int,
        width: int,
        height: int,
    ) -> None:
        """`height` rows of `width` bytes between pitched device pointers, on the
        copy engine (a peer mapping is a device pointer like any other)."""
        desc = _Memcpy2D(
            srcMemoryType=_CU_MEMORYTYPE_DEVICE,
            srcDevice=src,
            srcPitch=src_pitch,
            dstMemoryType=_CU_MEMORYTYPE_DEVICE,
            dstDevice=dst,
            dstPitch=dst_pitch,
            WidthInBytes=width,
            Height=height,
        )
        rc = self._copy2d(desc, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"cuMemcpy2DAsync failed with CUresult {rc}")


class _PipelinePool:
    """Receive slots, output blocks and flags that every pipelined call of one
    dtype shares, grown to the largest call seen rather than kept per shape.

    One set serves every call, with no slot per call parity. Rank r sends a
    group's output blocks only after attending over its slot, and peer p
    returns from a call only after merging all of r's blocks; p writes r's
    slots for the next call only after that, so after r has read them. And p
    writes its next block into r's output block only after attending over r's
    rows of that call, which r sends only after its own previous call
    returned, so after r merged p's previous block.
    """

    def __init__(self, state, dtype, in_numel: int, out_numel: int, groups: int):
        world = state.world
        self.sizes = (in_numel, out_numel, groups)
        zeros = lambda n, dt=dtype: ipc_shareable_zeros(n, dtype=dt)
        self.inb = state._share(zeros(in_numel), state.group)
        self.outb = state._share(zeros(out_numel), state.group)
        # fin[p]: groups peer p has delivered; fout[g, p]: calls whose group g
        # peer p has delivered. Groups finish on separate streams, so a single
        # output counter could be lowered by a signal that lands late.
        self.fin = state._share(zeros(world, dt=torch.int32), state.group)
        self.fout = state._share(zeros(groups * world, dt=torch.int32), state.group)
        self.inb_ptr = [t.data_ptr() for t in self.inb]
        self.outb_ptr = [t.data_ptr() for t in self.outb]
        self.fin_ptr = [t.data_ptr() for t in self.fin]
        self.fout_ptr = [t.data_ptr() for t in self.fout]
        self.calls = 0
        self.groups_sent = 0
        # the caller's q/k for each peer block when a fill writes them; v moves
        # straight from its source
        self.send = None

    def nbytes(self, esz: int) -> int:
        return (self.sizes[0] + self.sizes[1]) * esz


class _PipelineSlots:
    """Where one plan's receive slots and output blocks sit in the pool.

    Receive slots, per head group and part: one contiguous ``[batch, rows,
    group_heads, head_dim]`` tensor laid out as attention reads it (see
    ``_PipelinePlan``). Output blocks are source-major: block ``(source,
    group)`` is that rank's output rows for this rank, one ``[batch, out_rows,
    group_heads, head_dim]`` block in the output's row order, copied into the
    merged output as it arrives.
    """

    def __init__(self, plan: _PipelinePlan, dtype):
        self.plan = plan
        self.dtype = dtype

        self.esz = torch.empty((), dtype=dtype).element_size()
        self.rows = [plan.rows(part) for part in range(3)]
        self.group_slot_numel = [
            tuple(plan.slot_numel(part, g) for g in range(plan.groups))
            for part in range(3)
        ]
        part_total = [sum(numels) for numels in self.group_slot_numel]
        self.part_offset = (0, part_total[0], part_total[0] + part_total[1])
        self.group_slot_offset = []
        for part in range(3):
            cursor = self.part_offset[part]
            offsets = []
            for n in self.group_slot_numel[part]:
                offsets.append(cursor)
                cursor += n
            self.group_slot_offset.append(tuple(offsets))
        self.in_total = sum(part_total)
        self.group_out_numel = tuple(
            plan.out_block_numel(g) for g in range(plan.groups)
        )
        out_offsets = []
        cursor = 0
        for n in self.group_out_numel:
            out_offsets.append(cursor)
            cursor += n
        self.group_out_offset = tuple(out_offsets)
        self.out_source_numel = cursor
        self.out_total = plan.world * self.out_source_numel
        # raw addresses: the copies are issued per call from plain integers,
        # since a tensor view per copy costs more host time than the copy
        self.group_row_bytes = [
            tuple(
                plan.group_heads(part, g) * plan.head_dim * self.esz
                for g in range(plan.groups)
            )
            for part in range(3)
        ]
        self.group_send_numel = tuple(
            2 * plan.s_local * plan.group_heads(0, g) * plan.head_dim
            for g in range(plan.groups)
        )
        send_offsets = []
        cursor = 0
        for n in self.group_send_numel:
            send_offsets.append(cursor)
            cursor += n
        self.group_send_offset = tuple(send_offsets)
        self.send_peer_numel = cursor
        self.send_total = plan.world * self.send_peer_numel
        # Keep uniform-plan aliases for callers/fast paths that index uniform slots.
        if plan.is_uniform:
            self.part_numel = [self.group_slot_numel[part][0] for part in range(3)]
            self.out_numel = self.group_out_numel[0]
            self.row_bytes = [self.group_row_bytes[part][0] for part in range(3)]
            self.send_numel = self.group_send_numel[0]

    def slot_ptr(self, pool, member, group, part, batch_row, row) -> int:
        elems = self.group_slot_offset[part][group]
        rb = self.group_row_bytes[part][group]
        return (
            pool.inb_ptr[member]
            + elems * self.esz
            + (batch_row * self.rows[part] + row) * rb
        )

    def out_block_ptr(self, pool, member, source, group) -> int:
        block = source * self.out_source_numel + self.group_out_offset[group]
        return pool.outb_ptr[member] + block * self.esz

    def slot(self, pool, member: int, group: int, part: int) -> torch.Tensor:
        """``member``'s receive slot, mapped in this rank's context."""
        plan = self.plan
        start = self.group_slot_offset[part][group]
        gh = plan.group_heads(part, group)
        numel = self.group_slot_numel[part][group]
        return (
            pool.inb[member]
            .narrow(0, start, numel)
            .view(plan.batch, plan.rows(part), gh, plan.head_dim)
        )

    def send_block(self, pool, peer: int, group: int) -> torch.Tensor:
        plan = self.plan
        need = self.send_total
        if pool.send is None or pool.send.numel() < need:
            pool.send = torch.empty(need, dtype=self.dtype, device=pool.inb[0].device)
        offset = peer * self.send_peer_numel + self.group_send_offset[group]
        return pool.send.narrow(0, offset, self.group_send_numel[group]).view(
            2, plan.s_local, plan.group_heads(0, group), plan.head_dim
        )


class IpcA2AMultiState:
    def __init__(self):
        self.ops = None
        # insertion-ordered so eviction is identical on every rank
        self.staging = OrderedDict()
        self._captured_staging: set[tuple[int, torch.dtype]] = set()
        self.flags = None
        self.peer_flags = None
        self.seq = None
        self.timed_out = None
        self.peer_timed_out = None
        self.budget_ns = 0
        self.max_buffers = 0
        self.calls = 0
        self.rank = None
        self.world = 0
        self.group = None
        self.failed = False
        self.inited = False
        self.memops = None
        self.pipe_in = None
        self.pipe_group_streams = []
        # pipeline shapes whose buffers did not fit on some rank; agreed by all
        self.declined = set()
        # (shape, caller signature) checked against the sequential exchange,
        # by outcome; agreed by all
        self.verified = set()
        self.mismatched = set()
        # call shapes -> the plan they resolve to, None when they cannot
        # pipeline; repeated calls skip straight to the answer
        self.plans = {}
        # (sm_count, capability) agreed across the Ulysses group so
        # heterogeneous peers pick the exact same auto head-group partition
        self.plan_device_profile = None
        self.min_waves = _MIN_GROUP_WAVES
        # (dtype, row width) of the head-group copies already compiled
        self.prebuilt = set()
        # dtype -> the _PipelinePool every pipelined call of that dtype uses
        self.pools = {}
        # ("pipeline", plan, dtype) -> its _PipelineSlots
        self.slots = {}

    def reset(self) -> None:
        """Drop mappings that belong to a model-parallel group being replaced."""
        self.__init__()

    def drop_staging(self) -> None:
        if not self.staging and not self.pools:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # A graph may outlive the warmup probe. Group reset releases its mappings.
        for key in list(self.staging):
            if key not in self._captured_staging:
                del self.staging[key]
        self.pools.clear()
        if torch.cuda.is_available():
            torch.cuda.ipc_collect()

    def _release_shared(self) -> None:
        """Free the buffers just dropped on every rank; a group collective.

        A shared block outlives its last local reference until each peer has
        closed its mapping, and then only when the IPC limbo is collected.
        """
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        torch.cuda.ipc_collect()

    def _share(self, t: torch.Tensor, group) -> list[torch.Tensor]:
        """Every member's `t`, peers' re-opened in the LOCAL device context
        (a mapping is only dereferenceable from the context that opened it).

        Each peer gets its own handle: torch counts one reference per handle and
        frees `t` only once that count is back to zero, so one handle opened by
        world - 1 peers never frees it (every dropped pool or staging buffer
        stayed allocated)."""

        mine = [
            None if member == self.rank else export_peer_tensor(t)
            for member in range(self.world)
        ]
        handles: list = [None] * self.world
        gather_values(handles, mine, group=group)
        out = []
        for member, theirs in enumerate(handles):
            if member == self.rank:
                out.append(t)
                continue
            out.append(open_peer_tensor(theirs[self.rank]))
        return out

    def init(self, group) -> int:
        """Initialize IPC and return this rank's proposed pipeline wave floor."""
        import ctypes

        self.rank = dist.get_rank(group=group)
        self.world = dist.get_world_size(group=group)
        self.group = group
        dev = torch.cuda.current_device()
        devices, plan_device_profile = _member_devices_and_profile(group, dev)
        peers = [d for member, d in enumerate(devices) if member != self.rank]
        missing = [d for d in peers if not torch.cuda.can_device_access_peer(dev, d)]
        memops_error = None
        try:
            memops = _StreamMemOps()
        except _Unsupported as e:
            memops_error = e
        # agree before the handle exchange below: a rank that bailed out here
        # alone would leave the others blocked inside that collective
        usable = int(not missing and memops_error is None)
        agreed = torch.tensor([usable], dtype=torch.int32, device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if agreed.item() == 0:
            if missing:
                raise _Unsupported(
                    f"a Ulysses rank lacks peer-to-peer access (CUDA device {dev} "
                    f"cannot reach {missing})"
                )
            raise _Unsupported(
                str(memops_error) if memops_error else "a Ulysses peer is unsupported"
            )
        cudart = ctypes.CDLL("libcudart.so")
        for peer_dev in peers:
            # kernel-level dereference of peer mappings needs explicit peer access
            cudart.cudaDeviceEnablePeerAccess(peer_dev, 0)
        # access enabled at worker start (worker_bootstrap) leaves
        # cudaErrorPeerAccessAlreadyEnabled behind; it is not this call's failure
        cudart.cudaGetLastError()
        # peer access is a capability, not delivery: across CPU sockets (topo SYS)
        # a peer write can never land, and the front-end waits on it never return
        if not self._peer_writes_delivered(memops):
            raise _Unsupported(
                "a stream write into a peer's memory never arrived (peer access "
                "is reported but not delivered, e.g. PCIe across CPU sockets)"
            )
        self.ops = load_ipc_a2a_sync()
        self.memops = memops
        # flags[p] is written by peer p; seq[p] counts the calls sent to p
        self.flags = ipc_shareable_zeros(self.world, dtype=torch.int32)
        self.seq = torch.zeros(self.world, dtype=torch.int32, device="cuda")
        self.timed_out = ipc_shareable_zeros(1, dtype=torch.int32)
        self.budget_ns = int(envs.SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS * 1e6)
        self.max_buffers = envs.SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS
        try:
            self.peer_flags = self._share(self.flags, group)
            self.peer_timed_out = self._share(self.timed_out, group)
        except RuntimeError as e:
            raise RuntimeError(
                f"sharing the signal flags over CUDA IPC failed: {e}"
            ) from e
        self.plan_device_profile = plan_device_profile
        self.inited = True
        return _local_min_waves(devices)

    def _peer_writes_delivered(self, memops) -> bool:
        """Whether a stream write into every peer's memory lands there, agreed
        by the whole group so that every member takes the same path."""
        probe = ipc_shareable_zeros(self.world, dtype=torch.int32)
        mapped = self._share(probe, self.group)
        expected = [
            0 if member == self.rank else _PEER_WRITE_PROBE
            for member in range(self.world)
        ]
        delivered, error = False, None
        # a rank that fails locally still votes below: leaving early would
        # strand its peers in the collectives
        try:
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            for member, buffer in enumerate(mapped):
                if member != self.rank:
                    memops.write(stream, buffer[self.rank], _PEER_WRITE_PROBE)
            deadline = time.monotonic() + _PEER_WRITE_TIMEOUT_S
            while not delivered and time.monotonic() < deadline:
                delivered = probe.tolist() == expected
                if not delivered:
                    time.sleep(0.001)
        except Exception as e:
            error = e
        agreed = torch.tensor([int(delivered)], dtype=torch.int32, device="cuda")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=self.group)
        # keep the probe mappings alive until every member is past its writes
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        if error is not None:
            raise error
        return bool(agreed.item())

    def get_staging(self, chunk: int, dtype: torch.dtype) -> list[torch.Tensor] | None:
        """Share two receive slots per dtype across plain equal-split exchanges.

        Growth replaces the last allocation unless a graph captured its address.
        Allocation and eviction are collective and only allowed outside capture.
        """
        capturing = torch.cuda.is_current_stream_capturing()
        key = next((k for k in reversed(self.staging) if k[1] == dtype), None)
        if key is None or chunk > key[0]:
            if capturing or not self._reserve_staging(key):
                return None
            key = (chunk, dtype)
            local = ipc_shareable_zeros(2, self.world, chunk, dtype=dtype)
            self.staging[key] = self._share(local, self.group)

        if capturing:
            self._captured_staging.add(key)
        buffers = self.staging[key]
        if chunk == key[0]:
            return buffers
        # Trim each slot's contiguous prefix, preserving the second slot's offset.
        return [
            b.flatten(1)[:, : self.world * chunk].view(2, self.world, chunk)
            for b in buffers
        ]

    def _reserve_staging(self, previous: tuple[int, torch.dtype] | None) -> bool:
        if previous is not None and previous not in self._captured_staging:
            victim = previous
        elif len(self.staging) < self.max_buffers:
            return True
        else:
            victim = next(
                (k for k in self.staging if k not in self._captured_staging), None
            )
            if victim is None:
                return False

        # Queued copies may still target the old peer mappings.
        torch.cuda.synchronize()
        del self.staging[victim]
        self._release_shared()
        return True

    def pipelined_attention(
        self,
        q,
        k,
        v,
        attend,
        groups: int,
        fill=None,
        sequential=None,
        signature=None,
        replicated=(None, None, None),
        replicated_first: bool = True,
        attend_into=None,
        fill_all=None,
        seq_lens=None,
    ):
        """Ulysses attention with the head exchange pipelined against it.

        q/k/v are ``[batch, s_local, heads, head_dim]`` sequence shards with
        every head (``[s_local, heads, head_dim]`` reads as batch 1 and returns
        that shape); k and v may have fewer heads than q (GQA).
        ``replicated`` optionally holds, per part, ``[batch, n, heads,
        head_dim]`` rows every rank holds (text tokens); they stay out of the
        exchange, attend before the gathered sequence when
        ``replicated_first`` and after it otherwise, and their output, all
        heads, leads (or trails) the returned rows.

        ``attend(q, k, v)`` runs attention on one head group, ``[batch, rows,
        heads / (world * groups), head_dim]`` per part in the sequence order
        above, and must treat heads independently, which keeps the result
        bit-identical to the sequential exchange. Group g's peer copies run on
        the copy engine while group g-1 attends, and each group attends on its
        own stream and sends its output from there, so no stream waits on a
        kernel still running on another. A same-device copy runs on the SMs and
        would wait out a running attention, so this rank's own rows of every
        group go into its slots in one pass before the first group attends.
        Returns the output rows of this rank, or None when this call cannot
        pipeline. ``groups < 0`` picks the count and steps aside, on every
        rank, when the buffers would not fit.

        ``fill(head_start, head_count, q_dst, k_dst)``, when given (batch 1,
        no replicated rows, as many k as q heads), writes those heads' q and k
        into two [s_local, head_count, head_dim] blocks in place of a copy
        (the caller's QK-norm writes its output there); blocks for this rank
        go straight into its own receive slot, and v always moves straight
        from ``v``. It is only called once the call is known to pipeline.

        ``fill_all(blocks, part)`` is ``fill`` given every block at once, as a list of
        ``(head_start, head_count, q_dst, k_dst)`` (for a norm over all heads of a row,
        which one pass then writes everywhere), for q (``part`` 0) and then k (1), so q
        is on its way while k is filled.

        ``attend_into(q, k, v, out)``, when given, writes what ``attend``
        returns into ``out`` (any token stride); with ``out=None`` it only says
        whether it serves those inputs. Each group then attends straight into a
        token-major buffer of every row and head whose rows of this rank are the
        output, so only the peers' rows move: out on the copy engine, back in
        one pass.

        ``sequential()``, when given, returns what the sequential exchange
        gives for this call. The first call per plan and ``signature`` (the
        caller's attention setup) runs both and keeps the pipeline for them
        only if every rank sees the same bytes, so a backend that does not
        treat a head group as it treats those heads in the full call never
        changes a result. It runs the sequential exchange first, with the
        pool released so that call never holds both at once, unless the pool
        already covers this call and every rank has room for both.
        """
        world, r = self.world, self.rank
        filled = fill is not None or fill_all is not None
        squeeze = q.dim() == 3
        if squeeze:
            q, k, v = q[None], k[None], v[None]
        parts = (q, k, v)
        replicated = tuple(replicated)
        batch, s_local, _, head_dim = q.shape
        auto = groups < 0
        seq_lens_key = None if seq_lens is None else tuple(int(s) for s in seq_lens)
        shapes = (
            q.shape,
            k.shape,
            v.shape,
            tuple(None if t is None else t.shape for t in replicated),
            replicated_first,
            groups,
            filled,
            seq_lens_key,
        )
        if shapes not in self.plans:
            self.plans[shapes] = self._plan(
                q, k, v, replicated, replicated_first, groups, filled, seq_lens_key
            )
        plan = self.plans[shapes]
        if plan is None:
            return None
        groups = plan.groups

        # each token's heads of one group must be one contiguous run to move
        # with a pitched copy
        copied = [v] if filled else [q, k, v]
        copied += [t for t in replicated if t is not None]
        if not all(t.stride(-1) == 1 and t.stride(-2) == head_dim for t in copied):
            return None
        key = ("pipeline", plan, q.dtype)
        check = None if sequential is None else (key, signature)
        if check in self.mismatched:
            return None
        if check in self.verified:
            check = None
        slots = self.slots.get(key)
        if slots is None:
            slots = self.slots[key] = _PipelineSlots(plan, q.dtype)
        pool = self.pools.get(q.dtype)
        sizes = (slots.in_total, slots.out_total, groups)
        if pool is not None:
            sizes = tuple(map(max, sizes, pool.sizes))
        reference = None
        grow = pool is None or pool.sizes != sizes
        if grow:
            sizes = (
                math.ceil(sizes[0] * _POOL_HEADROOM),
                math.ceil(sizes[1] * _POOL_HEADROOM),
                sizes[2],
            )
        if grow or check is not None:
            if torch.cuda.is_current_stream_capturing() or key in self.declined:
                return None
            esz = q.element_size()
            need = (sizes[0] + sizes[1]) * esz
            if filled:
                need += slots.send_total * esz
            # A first sight the pool already covers keeps the pool through the
            # sequential reference when every rank has room for both: dropping
            # it re-shares every buffer over IPC, 0.17-0.23 s per new shape on
            # 4 x B300.
            keep = not grow and self._fits_on_every_rank(need)
            if not keep:
                held = 0 if pool is None else pool.nbytes(esz)
                if auto and not self._fits_on_every_rank(need, reclaimable=held):
                    logger.info(
                        "Ulysses pipeline buffers (%.1f GiB) do not fit; using the "
                        "sequential exchange for this shape",
                        need / 2**30,
                    )
                    self.declined.add(key)
                    return None
                if pool is not None:
                    # queued copies may still target the old mappings
                    torch.cuda.synchronize()
                    del self.pools[q.dtype]
                    pool = None
                    self._release_shared()
            if check is not None:
                reference = sequential()
            if pool is None:
                pool = self.pools[q.dtype] = _PipelinePool(self, q.dtype, *sizes)
        if self.pipe_in is None:
            self.pipe_in = torch.cuda.Stream()
        while len(self.pipe_group_streams) < groups:
            self.pipe_group_streams.append(torch.cuda.Stream())
        mem, cin = self.memops, self.pipe_in
        main = torch.cuda.current_stream()
        base = pool.groups_sent
        pool.groups_sent += groups
        pool.calls += 1
        call = pool.calls
        peers = [(r + step) % world for step in range(1, world)]
        esz = q.element_size()
        head_bytes = head_dim * esz
        group_row_bytes = slots.group_row_bytes
        # first head of block (p, g) of a part
        start = lambda p, g, part: (
            p * plan.local_heads(part) + plan.group_head_offset(part, g)
        )
        # (address, batch pitch, token pitch) of each part's shard and replicated rows
        src = [(t.data_ptr(), t.stride(0) * esz, t.stride(1) * esz) for t in parts]
        rep_src = [
            None if t is None else (t.data_ptr(), t.stride(0) * esz, t.stride(1) * esz)
            for t in replicated
        ]
        my_shard_row = [plan.shard_row(part, r) for part in range(3)]

        def send_rows(stream, part, p, g):
            # my shard of one part and head group into rank p's receive slot
            ptr, batch_pitch, token_pitch = src[part]
            ptr += start(p, g, part) * head_bytes
            rb = group_row_bytes[part][g]
            for b in range(batch):
                mem.copy2d(
                    stream,
                    slots.slot_ptr(pool, p, g, part, b, my_shard_row[part]),
                    rb,
                    ptr + b * batch_pitch,
                    token_pitch,
                    rb,
                    s_local,
                )

        def place_replicated(stream, part, g):
            # rows every rank holds go straight into my own slot
            n = plan.replicated[part]
            if not n:
                return
            ptr, batch_pitch, token_pitch = rep_src[part]
            ptr += start(r, g, part) * head_bytes
            row = plan.replicated_row(part)
            rb = group_row_bytes[part][g]
            for b in range(batch):
                mem.copy2d(
                    stream,
                    slots.slot_ptr(pool, r, g, part, b, row),
                    rb,
                    ptr + b * batch_pitch,
                    token_pitch,
                    rb,
                    n,
                )

        def copy_own_rows(part):
            # my shard of one part into my own receive slots
            inb = pool.inb[r]
            if plan.is_uniform:
                gh = plan.group_heads(part)
                width = gh * head_dim
                head0 = start(r, 0, part)
                shard = parts[part][:, :, head0 : head0 + groups * gh]
                dst = inb.as_strided(
                    (groups, batch, s_local, width),
                    (slots.part_numel[part], slots.rows[part] * width, width, 1),
                    inb.storage_offset()
                    + slots.part_offset[part]
                    + my_shard_row[part] * width,
                )
                copy_head_groups(
                    shard.unflatten(2, (groups, gh)).flatten(3).permute(2, 0, 1, 3), dst
                )
                return
            for g in range(groups):
                gh = plan.group_heads(part, g)
                width = gh * head_dim
                head0 = start(r, g, part)
                src_g = parts[part][:, :, head0 : head0 + gh].flatten(2).unsqueeze(0)
                dst_g = inb.as_strided(
                    (1, batch, s_local, width),
                    (
                        slots.group_slot_numel[part][g],
                        slots.rows[part] * width,
                        width,
                        1,
                    ),
                    inb.storage_offset()
                    + slots.group_slot_offset[part][g]
                    + my_shard_row[part] * width,
                )
                copy_head_groups(src_g, dst_g)

        # Allocate output buffers before publishing events to group streams;
        # later work on main can free in-flight temporaries the allocator reuses.
        into = (
            attend_into is not None
            and not squeeze
            and not any(plan.replicated)
            and all(
                attend_into(*(slots.slot(pool, r, g, part) for part in range(3)), None)
                for g in range(1 if plan.is_uniform else groups)
            )
        )
        my_out_rows = plan.out_rows_for(r)
        if into:
            # zero-copy output: every row of every head, this rank's rows returned
            full = torch.empty(
                batch,
                plan.total_shard_rows(),
                plan.heads[0],
                head_dim,
                dtype=q.dtype,
                device=q.device,
            )
            merged = full[:, my_shard_row[0] : my_shard_row[0] + s_local]
        else:
            merged = torch.empty(
                batch,
                my_out_rows,
                plan.heads[0],
                head_dim,
                dtype=q.dtype,
                device=q.device,
            )
        ready = main.record_event()
        # my own rows of every group, here and in one pass per part: a same-device
        # copy runs on the SMs, so on the copy stream it would wait out the
        # previous group's attention and hold up the peer sends queued behind it
        if fill_all is None:
            for part in (2,) if filled else range(3):
                copy_own_rows(part)
        for g in range(groups):
            for part in range(3):
                place_replicated(main, part, g)
        placed = main.record_event()
        own, sent = [], []

        if fill_all is not None:
            own_rows = lambda part, g: slots.slot(pool, r, g, part)[
                0, my_shard_row[part] : my_shard_row[part] + s_local
            ]
            blocks = []
            for g in range(groups):
                hg = plan.group_heads(0, g)
                for p in peers:
                    qk = slots.send_block(pool, p, g)
                    blocks.append((start(p, g, 0), hg, qk[0], qk[1]))
                blocks.append((start(r, g, 0), hg, own_rows(0, g), own_rows(1, g)))
            for part in range(2):
                fill_all(blocks, part)
                sent.append(main.record_event())
            # v's own rows after the fill, on the SMs while the copy engine sends it
            copy_own_rows(2)
            own = [main.record_event()] * groups
        elif fill is not None:
            # group by group: the peers' blocks first, so their copies start
            # while this rank fills its own block straight into its slot
            own_rows = lambda part, g: slots.slot(pool, r, g, part)[
                0, my_shard_row[part] : my_shard_row[part] + s_local
            ]
            for g in range(groups):
                hg = plan.group_heads(0, g)
                for p in peers:
                    qk = slots.send_block(pool, p, g)
                    fill(start(p, g, 0), hg, qk[0], qk[1])
                sent.append(main.record_event())
                fill(start(r, g, 0), hg, own_rows(0, g), own_rows(1, g))
                own.append(main.record_event())
        cin.wait_event(ready)
        with torch.cuda.stream(cin):
            for g in range(groups):
                for p in peers:
                    send_rows(cin, 2, p, g)
                    if not filled:
                        send_rows(cin, 0, p, g)
                        send_rows(cin, 1, p, g)
                chunk = s_local * group_row_bytes[0][g]
                if fill_all is not None:
                    # q, then k as soon as its pass is done
                    for part in range(2):
                        cin.wait_event(sent[part])
                        for p in peers:
                            mem.copy2d(
                                cin,
                                slots.slot_ptr(pool, p, g, part, 0, my_shard_row[part]),
                                chunk,
                                slots.send_block(pool, p, g).data_ptr() + part * chunk,
                                chunk,
                                chunk,
                                1,
                            )
                elif filled:
                    cin.wait_event(sent[g])
                    for p in peers:
                        q_slot = slots.slot_ptr(pool, p, g, 0, 0, my_shard_row[0])
                        k_slot = slots.slot_ptr(pool, p, g, 1, 0, my_shard_row[1])
                        # q then k: two rows of `chunk`, one part apart in the slot
                        mem.copy2d(
                            cin,
                            q_slot,
                            k_slot - q_slot,
                            slots.send_block(pool, p, g).data_ptr(),
                            chunk,
                            chunk,
                            2,
                        )
                for p in peers:
                    mem.write(cin, pool.fin_ptr[p] + 4 * r, base + g + 1)
        # Head block b = p * groups + g of the output is group g of rank p's
        # heads. Each group stream writes its blocks as soon as they exist, so
        # the merge overlaps the groups still attending instead of trailing them.
        merged_ptr = merged.data_ptr()
        merged_row = plan.heads[0] * head_bytes
        shard_out, rep_out = plan.out_shard_row, plan.out_replicated_row
        n_rep, rep_row = plan.replicated[0], plan.replicated_row(0)
        done = []
        serialize_attn = _serialize_group_attention()
        prev_attend_done = None
        for g in range(groups):
            stream = self.pipe_group_streams[g]
            stream.wait_event(own[g] if filled else placed)
            with torch.cuda.stream(stream):
                if g == 0:
                    # bounded: a peer that sends nothing this call expires here
                    self.wait_peers(pool.fin_ptr[r], base + 1, TIMEOUT_PIPELINE_INPUT)
                else:
                    # front-end waits hold no SM while earlier groups attend (a
                    # wait kernel per group slowed the q/k-filled call 1.2% at
                    # 11648 rows per rank on B300); a peer that stops after its
                    # first group expires in the output wait
                    for p in peers:
                        mem.wait(stream, pool.fin_ptr[r] + 4 * p, base + g + 1)
                if serialize_attn and prev_attend_done is not None:
                    # Serialize attention kernels across group streams so 2-CTA
                    # SM100 kernels do not self-contend on SMs, while input/output
                    # peer copies stay overlapped on cin / prior group streams.
                    stream.wait_event(prev_attend_done)
                hq = plan.group_heads(0, g)
                out_row = group_row_bytes[0][g]
                views = [slots.slot(pool, r, g, part) for part in range(3)]
                if into:
                    out = full[:, :, start(r, g, 0) : start(r, g, 0) + hq]
                    attend_into(*views, out)
                    attended = stream.record_event()
                    if serialize_attn:
                        prev_attend_done = attended
                    for p in peers:
                        # the peer's rows of this group, out of the token-major buffer
                        peer_s = plan.rank_rows(p)
                        peer_block_batch = peer_s * out_row
                        src_rows = out[:, plan.shard_row(0, p) :]
                        for b in range(batch):
                            mem.copy2d(
                                stream,
                                slots.out_block_ptr(pool, p, r, g)
                                + b * peer_block_batch,
                                out_row,
                                src_rows[b].data_ptr(),
                                merged_row,
                                out_row,
                                peer_s,
                            )
                    for p in peers:
                        mem.write(stream, pool.fout_ptr[p] + 4 * (g * world + r), call)
                    done.append(stream.record_event())
                    continue
                if squeeze:
                    out = attend(*(t[0] for t in views)).contiguous()[None]
                else:
                    out = attend(*views).contiguous()
                if serialize_attn:
                    prev_attend_done = stream.record_event()
                out_ptr = out.data_ptr()
                out_batch = out.stride(0) * esz
                for p in peers:
                    # this peer's rows and the replicated rows every rank needs,
                    # one contiguous run per batch row
                    peer_s = plan.rank_rows(p)
                    peer_block_batch = plan.out_rows_for(p) * out_row
                    block = slots.out_block_ptr(pool, p, r, g)
                    runs = [(shard_out, plan.shard_row(0, p), peer_s)]
                    if n_rep:
                        runs.append((rep_out, rep_row, n_rep))
                    for dst_row, src_row, n in runs:
                        mem.copy2d(
                            stream,
                            block + dst_row * out_row,
                            peer_block_batch,
                            out_ptr + src_row * out_row,
                            out_batch,
                            n * out_row,
                            batch,
                        )
                for p in peers:
                    mem.write(stream, pool.fout_ptr[p] + 4 * (g * world + r), call)
                own_head = merged_ptr + start(r, g, 0) * head_bytes
                for b in range(batch):
                    runs = [(shard_out, my_shard_row[0], s_local)]
                    if n_rep:
                        runs.append((rep_out, rep_row, n_rep))
                    for dst_row, src_row, n in runs:
                        mem.copy2d(
                            stream,
                            own_head + (b * my_out_rows + dst_row) * merged_row,
                            merged_row,
                            out_ptr + b * out_batch + src_row * out_row,
                            out_row,
                            out_row,
                            n,
                        )
                if g < groups - 1:
                    # front-end waits: a wait kernel here holds an SM while the
                    # next group attends (FA3, Ulysses 4 on H200: +2% denoise)
                    for p in peers:
                        mem.wait(stream, pool.fout_ptr[r] + 4 * (g * world + p), call)
                else:
                    # bounded, over every group's blocks, once this rank is done
                    # attending
                    self.wait_peers(
                        pool.fout_ptr[r], call, TIMEOUT_PIPELINE_OUTPUT, rows=groups
                    )
                for p in peers:
                    # the block and the merged output both have one row pitch
                    # across the batch, so a single copy covers every batch row
                    mem.copy2d(
                        stream,
                        merged_ptr + start(p, g, 0) * head_bytes,
                        merged_row,
                        slots.out_block_ptr(pool, r, p, g),
                        out_row,
                        out_row,
                        batch * my_out_rows,
                    )

                done.append(stream.record_event())

        def gather(first: int, stop: int) -> None:
            # the peers' blocks of this rank's rows for groups [first, stop), one pass each
            for g in range(first, stop):
                self.wait_peers(
                    pool.fout_ptr[r] + 4 * g * world, call, TIMEOUT_PIPELINE_OUTPUT
                )
            outb = pool.outb[r]
            if plan.is_uniform:
                hq = plan.group_heads(0)
                width = hq * head_dim
                for p in peers:
                    blocks = outb.as_strided(
                        (stop - first, batch, my_out_rows, width),
                        (slots.out_numel, my_out_rows * width, width, 1),
                        outb.storage_offset()
                        + p * slots.out_source_numel
                        + slots.group_out_offset[first],
                    )
                    h0 = start(p, first, 0)
                    heads = merged[:, :, h0 : h0 + (stop - first) * hq]
                    copy_head_groups(
                        blocks,
                        heads.unflatten(2, (stop - first, hq))
                        .flatten(3)
                        .permute(2, 0, 1, 3),
                    )
                return
            for p in peers:
                for g in range(first, stop):
                    hq = plan.group_heads(0, g)
                    width = hq * head_dim
                    block = outb.as_strided(
                        (1, batch, my_out_rows, width),
                        (slots.group_out_numel[g], my_out_rows * width, width, 1),
                        outb.storage_offset()
                        + p * slots.out_source_numel
                        + slots.group_out_offset[g],
                    )
                    h0 = start(p, g, 0)
                    copy_head_groups(
                        block, merged[:, :, h0 : h0 + hq].flatten(2).unsqueeze(0)
                    )

        if into and groups > 1:
            # once the last group has attended, the SMs gather the earlier groups
            # while the last group's blocks are still on the copy engines
            main.wait_event(attended)
            gather(0, groups - 1)
        for event in done:
            main.wait_event(event)
        if into:
            gather(groups - 1 if groups > 1 else 0, groups)
        # the next call's fill rewrites `send` and the caller may free `v`, both
        # read by the copy stream
        main.wait_stream(cin)
        if squeeze:
            merged = merged[0]
        if check is not None:
            return self._first_sight(check, merged, reference)
        return merged

    def _prebuild_group_copies(
        self, plan: _PipelinePlan, dtype, *, auto: bool = False
    ) -> None:
        """Compile the head-group copy for every group count these heads can
        pipeline with: a shorter sequence picks fewer groups (or non-uniform
        group widths for prime local head counts), so wider rows, which the
        warm-up may not meet (Ulysses 4: one width first met by a request)."""
        if not auto and plan.group_sizes:
            widths = {
                size * plan.head_dim
                for part in range(3)
                for size in plan.part_group_sizes(part)
            }
        elif not auto and plan.groups > 0:
            widths = {
                h // (plan.world * plan.groups) * plan.head_dim
                for h in plan.heads
                if plan.world > 0 and h % (plan.world * plan.groups) == 0
            }
        else:
            widths = {
                h // (plan.world * n) * plan.head_dim
                for h in plan.heads
                for n in _AUTO_PIPELINE_GROUPS
                if plan.world > 0 and h % (plan.world * n) == 0
            }
            max_groups = max(_AUTO_PIPELINE_GROUPS)
            for h in plan.heads:
                if plan.world > 0 and h % plan.world == 0:
                    local_h = h // plan.world
                    for n in range(2, min(max_groups, local_h) + 1):
                        base, rem = divmod(local_h, n)
                        widths.add(base * plan.head_dim)
                        if rem:
                            widths.add((base + 1) * plan.head_dim)
        new = {w for w in widths if (dtype, w) not in self.prebuilt}
        if new:
            prebuild_copy_head_groups(new, dtype, torch.cuda.current_device())
            self.prebuilt.update((dtype, w) for w in new)

    def _planning_device_profile(
        self,
    ) -> tuple[int, tuple[int, int] | None] | None:
        """Group-agreed ``(sm_count, capability)`` cached during ``init()`` for
        auto head-group planning, or the local device profile when running
        without a process group. Never runs a collective."""
        if self.plan_device_profile is not None:
            return self.plan_device_profile
        if self.group is not None:
            return None
        dev = torch.cuda.current_device()
        return (_sm_count(dev), _device_capability(dev))

    def _plan(
        self, q, k, v, replicated, replicated_first, groups, filled, seq_lens=None
    ):
        """The plan these shapes pipeline with, or None; agreed across the group."""
        world = self.world
        batch, s_local, _, head_dim = q.shape
        parts = (q, k, v)
        rows = tuple(0 if t is None else t.shape[1] for t in replicated)
        plan_seq_lens: tuple[int, ...] = ()
        plan_s_local = s_local
        if seq_lens is not None:
            if (
                len(seq_lens) != world
                or any(s <= 0 for s in seq_lens)
                or seq_lens[self.rank] != s_local
            ):
                return None
            if len(set(seq_lens)) > 1:
                if filled or any(rows):
                    return None
                plan_seq_lens = seq_lens
                plan_s_local = max(seq_lens)
        if (
            world < 2
            or k.shape != v.shape
            or any(
                t.shape[:2] != (batch, s_local) or t.shape[3] != head_dim for t in parts
            )
            or rows[1] != rows[2]
            or any(
                t is not None and t.shape != (batch, n, parts[i].shape[2], head_dim)
                for i, (t, n) in enumerate(zip(replicated, rows))
            )
            or (filled and (batch != 1 or any(rows) or q.shape != k.shape))
        ):
            return None
        plan = _PipelinePlan(
            batch=batch,
            s_local=plan_s_local,
            heads=tuple(t.shape[2] for t in parts),
            head_dim=head_dim,
            replicated=rows,
            replicated_first=replicated_first,
            world=world,
            groups=groups,
            seq_lens=plan_seq_lens,
        )
        auto = groups < 0
        if auto:
            profile = self._planning_device_profile()
            if profile is None:
                return None
            sm_count, capability = profile
            group_sizes = _auto_pipeline_group_sizes(
                plan, min_waves=self.min_waves, sm_count=sm_count, capability=capability
            )
        else:
            group_sizes = _explicit_pipeline_group_sizes(plan, groups)
        if not group_sizes:
            return None
        plan = dataclasses.replace(
            plan, groups=len(group_sizes), group_sizes=group_sizes
        )
        self._prebuild_group_copies(plan, q.dtype, auto=auto)
        return plan

    def _first_sight(self, check, merged, reference):
        """Keep the pipeline for `check` only if it matches the sequential
        exchange's `reference` byte for byte on every rank; a group collective."""
        same = torch.tensor(
            [int(torch.equal(merged, reference))], dtype=torch.int32, device="cuda"
        )
        dist.all_reduce(same, op=dist.ReduceOp.MIN, group=self.group)
        if same.item():
            self.verified.add(check)
            plan = check[0][1]
            logger.info(
                "Ulysses pipeline over %d head groups %s matches the "
                "sequential exchange",
                plan.groups,
                plan.part_group_sizes(0),
            )
            return merged
        self.mismatched.add(check)
        plan = check[0][1]
        logger.info(
            "Ulysses pipeline over %d head groups %s differs from the sequential "
            "exchange for %s under %s; keeping the sequential exchange",
            plan.groups,
            plan.part_group_sizes(0),
            plan,
            check[1],
        )
        return reference

    def _fits_on_every_rank(self, nbytes: int, reclaimable: int = 0) -> bool:
        """Whether every rank can spare twice `nbytes`, counting the allocator's
        cached blocks and `reclaimable` bytes it is about to free; a group
        collective, so all ranks reach the same answer."""
        free, _ = torch.cuda.mem_get_info()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        fits = torch.tensor(
            [int(free + cached + reclaimable >= 2 * nbytes)],
            dtype=torch.int32,
            device="cuda",
        )
        dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=self.group)
        return bool(fits.item())

    def exchange(self, send: torch.Tensor) -> torch.Tensor | None:
        """``all_to_all_single`` with equal splits: row p of the contiguous
        ``[world, chunk]`` `send` goes to rank p, and row p of the returned
        ``[world, chunk]`` view is what rank p sent me."""
        if send.shape[0] != self.world or not send.is_contiguous():
            return None
        buffers = self.get_staging(send[0].numel(), send.dtype)
        if buffers is None:
            return None
        slot = self.calls % 2
        self.calls += 1
        r = self.rank
        buffers[r][slot, r].copy_(send[r].view(-1), non_blocking=True)
        # Step k sends to r + k: every step is a permutation, so each rank
        # receives from exactly one peer at a time instead of all of them
        # converging on the same destination.
        peers = [(r + k) % self.world for k in range(1, self.world)]
        for p in peers:
            buffers[p][slot, r].copy_(send[p].view(-1), non_blocking=True)
            self.ops.bump_signal(
                self.seq.narrow(0, p, 1), self.peer_flags[p].narrow(0, r, 1)
            )
        for p in peers:
            self.ops.spin_wait(
                self.flags.narrow(0, p, 1),
                self.seq.narrow(0, p, 1),
                self.timed_out,
                self.peer_timed_out[p],
                self.budget_ns,
            )
        return buffers[r][slot]

    def wait_peers(self, flags: int, target: int, code: int, rows: int = 1) -> None:
        """Hold the current stream until every peer's entry of each row of this
        rank's int32 [rows, world] flag array at address ``flags`` reaches
        ``target``: one launch. A wait that outlasts the budget stores ``code`` +
        the peer in the timeout word, and every wait gives up at once while that
        word is set."""
        self.ops.wait_peers(
            self.timed_out,
            flags,
            rows,
            self.world,
            self.rank,
            target,
            code,
            self.budget_ns,
        )

    def check_timeout(self) -> None:
        """Fail the request on every rank if any rank's in-kernel peer wait
        expired; a group collective, run after each denoising stage (before
        anything decodes or saves its output).

        A rank that retired alone would post an NCCL all-to-all that its IPC
        peers never join, so agree across the whole group. Expiry means a peer
        went silent for the whole budget, so the stage computed on incomplete
        data. The transport is retired and IpcPeerTimeoutError marks the server
        unusable.
        """
        if self.failed or not self.inited:
            return
        codes = torch.empty(self.world, dtype=torch.int32, device="cuda")
        dist.all_gather_into_tensor(codes, self.timed_out, group=self.group)
        codes = codes.tolist()
        if not any(codes):
            return
        self.failed = True
        raise IpcPeerTimeoutError(
            describe_peer_timeouts(
                codes, dist.get_process_group_ranks(self.group), self.budget_ns / 1e9
            )
        )


IPC_A2A_MULTI = IpcA2AMultiState()


def ipc_a2a_multi_ready(group, enabled: bool) -> bool:
    """True when the N-rank transport is enabled and initialized on every
    member of `group` (initializes lazily on the first eager call)."""
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not enabled:
        return False
    if IPC_A2A_MULTI.group is not None and IPC_A2A_MULTI.group is not group:
        IPC_A2A_MULTI.reset()
    if IPC_A2A_MULTI.failed:
        return False
    if IPC_A2A_MULTI.inited:
        return True
    if not current_platform.is_cuda() or torch.cuda.is_current_stream_capturing():
        return False
    ok = True
    min_waves = _MIN_GROUP_WAVES
    try:
        min_waves = IPC_A2A_MULTI.init(group)
    except _Unsupported as e:
        logger.info("IPC all-to-all (multi-rank) unavailable (%s); using NCCL", e)
        ok = False
    except Exception as e:
        logger.debug("IPC all-to-all (multi-rank) initialization failed", exc_info=True)
        logger.warning("IPC all-to-all (multi-rank) unavailable (%s); using NCCL", e)
        ok = False
    # All ranks must agree on both transport and grouping. MIN over negated
    # floors keeps the larger floor if any rank cannot confirm PCIe.
    agreed = torch.tensor([int(ok), -min_waves], dtype=torch.int32, device="cuda")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    all_ok, neg_min_waves = agreed.tolist()
    if not all_ok:
        IPC_A2A_MULTI.reset()
        IPC_A2A_MULTI.failed = True
        return False
    IPC_A2A_MULTI.min_waves = -neg_min_waves
    return True


def plain_exchange_ready(group, nbytes: int) -> bool:
    """True when a plain all-to-all of `nbytes` per rank should take the copy
    engine: SGLANG_DIFFUSION_IPC_A2A_MULTI when it is set, else where it
    measured faster than NCCL. Every rank sends the same bytes, so every rank
    decides the same."""
    from sglang.multimodal_gen.runtime.platforms import current_platform

    enabled = envs.SGLANG_DIFFUSION_IPC_A2A_MULTI
    if enabled is None:
        threshold = _AUTO_PLAIN_MIN_BYTES.get(dist.get_world_size(group))
        enabled = (
            threshold is not None
            and nbytes >= threshold
            and current_platform.is_blackwell()
        )
    # Replay cannot advance the Python slot counter. Use NCCL even if
    # eager warmup already initialized the plain IPC transport.
    if enabled and torch.cuda.is_current_stream_capturing():
        return False
    return ipc_a2a_multi_ready(group, enabled)


def ulysses_pipelined_attention(
    q,
    k,
    v,
    attend,
    groups: int,
    fill=None,
    sequential=None,
    signature=None,
    replicated=(None, None, None),
    replicated_first: bool = True,
    attend_into=None,
    fill_all=None,
    seq_lens=None,
):
    """Pipelined Ulysses attention over the copy-engine transport, or None
    when the Ulysses group cannot use it (the caller keeps its NCCL path).
    See ``IpcA2AMultiState.pipelined_attention`` for the arguments."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
    from sglang.multimodal_gen.runtime.platforms import current_platform

    group = get_sp_group().ulysses_group
    if group is None:
        return None
    if current_platform.is_rocm():
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
            sdma_a2a_ready,
        )

        if (
            torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or not sdma_a2a_ready(group)
        ):
            return None
        return SDMA_A2A.pipelined_attention(
            q,
            k,
            v,
            attend,
            groups,
            fill=fill,
            sequential=sequential,
            signature=signature,
            replicated=replicated,
            replicated_first=replicated_first,
            attend_into=attend_into,
            fill_all=fill_all,
        )
    if not ipc_a2a_multi_ready(group, enabled=True):
        return None
    return IPC_A2A_MULTI.pipelined_attention(
        q,
        k,
        v,
        attend,
        groups,
        fill=fill,
        sequential=sequential,
        signature=signature,
        replicated=replicated,
        replicated_first=replicated_first,
        attend_into=attend_into,
        fill_all=fill_all,
        seq_lens=seq_lens,
    )
