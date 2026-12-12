"""JIT custom all-reduce (v2) over a decoupled storage plane.

The CUDA side is split into independent pieces:

- ``PushPlane``: the zero-filled symmetric push buffers plus a rank-local
  phase word shared by every push kernel.
- ``PullPlane``: the symmetric pull buffers plus the per-block semaphores
  guarding them. The buffers exist only because this class hands the
  all-reduce tensors that are not symmetric memory, so it stages them
  through; the K3 fused collectives bring their own symmetric input and
  borrow the semaphores alone.
- ``Communicator``: the two planes above (either may be absent), the handle
  every kernel takes, plus the pull launch widths.
- the all-reduce kernel: a pure function of ``(Communicator, input, algo,
  graph_params, use_multicast)`` with three algorithms (1shot_push /
  1shot_pull / 2shot_pull) and three pull data sources (eager pull buffer /
  CUDA-graph pointer table / multicast address).

The storage lives in the per-group symmetric workspace (``symm_workspace.py``),
shared with the other push/pull kernels; this class requests its share.

On single-node groups, CUDA-graph inputs are exchanged from Python after
capture (cudaIpc handles for cudaMalloc-backed pointers, FABRIC/POSIX-fd VMM mapping
for expandable segments) and written into a device-side pointer table
(``_peer_ptr_table``); the kernel captured in the graph dereferences its row at
replay time. Multi-node (MNNVL) groups skip direct graph-input registration
and use the torch symmetric-memory workspace during capture and replay too.
Their input tensors therefore do not require a VMM-backed caching allocator.
"""

import logging
from contextlib import contextmanager
from functools import cached_property
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.kernel_api_logging import _KERNEL_API_LOG_LEVEL
from sglang.kernels.ops.communication.all_reduce import (
    SUPPORTED_DTYPES,
    AllReduceAlgo,
    Communicator,
    IPCManager,
    custom_all_reduce,
    custom_all_reduce_rmsnorm,
    get_all_reduce_module,
    get_all_reduce_rmsnorm_module,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.srt.utils.cuda_vmm_utils import (
    VmmGraphInputManager,
    compute_graph_capture_bases,
    is_vmm_pointer,
)

from .configs.custom_all_reduce_v2 import (
    AllReduceConfig,
    get_all_reduce_config,
    get_supported_world_sizes,
)
from .custom_all_reduce_utils import (
    can_use_custom_all_reduce_with_nvlink,
    is_one_nvlink_clique,
    is_weak_contiguous,
)
from .dpx_hier_all_reduce import DpxHierAllReduce
from .gfx1250_fabric import probe_dpx_pairs, probe_spx
from .ring_simple_all_reduce import (
    HIER_RING_SIMPLE_BUFFER_SIZE,
    RING_SIMPLE_BUFFER_SIZE,
    HierRingSimpleAllReduce,
    RingSimpleAllReduce,
)
from .symm_workspace import (
    SymmetricBuffer,
    WorkspaceRequest,
    register_v2_push_slot_bytes,
    request_symm_workspace,
)

if TYPE_CHECKING:
    from tvm_ffi import Module

    from .symm_workspace import WorkspaceLease

logger = logging.getLogger(__name__)

_is_hip = is_hip()

_ALIGN_BYTES = 1024
_MAX_GRAPH_INPUTS = 131072
# Fused all-reduce + add + RMSNorm on gfx1250 TP8 (hidden 7168, CUDA graphs,
# back to back and with a 5 us late rank): the fused 1shot matches
# all-reduce + norm back to back and wins by 1.4-2.2 us with the late rank up to
# 256 KB, then loses by up to 3 us; the fused 2shot wins from 448 KB (7.8 us at
# 756 KB, where the all-reduce alone still takes 1shot_push), and in between
# every option is within ~1 us.
_FUSED_RMSNORM_1SHOT_MAX_BYTES = 256 * 1024
# At TP2 and TP4 (hidden 4096, CUDA graphs) the fused 2shot is at best even
# with all-reduce + norm and up to 7 us behind, while the fused 1shot wins up
# to 2 MB at TP2 (0.9-1.7 us) and 1 MB at TP4 (0.2-2 us); above these the two
# run apart.
_FUSED_RMSNORM_SMALL_TP_1SHOT_MAX_BYTES = {2: 2 << 20, 4: 1 << 20}
_FUSED_RMSNORM_PARTIALS = 4096
# resolved once at import time; explicit constructor sizes take precedence
_DEFAULT_MAX_SIZE = envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB.get() * 1024
# forced per-direction workspace sizes; highest priority, override both the
# tuned config and explicit constructor sizes (None = not forced)
_FORCE_PULL_SIZE_KB = envs.SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB.get()
_FORCE_PUSH_SIZE_KB = envs.SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB.get()


def _ceil_align(nbytes: int, align: int) -> int:
    return (nbytes + align - 1) // align * align


# gfx1250 SPX, world size: (inbox one-shot up to, inbox two-shot up to) bytes.
# Measured graph-mode crossovers against 1shot_push / 2shot_push; above them the
# push plane and the ring keep the sizes. Re-tune with the kernels.
_INBOX_RANGES = {2: (6 << 20, 0), 4: (1 << 20, 4 << 20)}
# kInboxWave and kInboxBuffers in push_inbox.cuh
_INBOX_PACK = 16
_INBOX_WAVE = 32
_INBOX_BUFFERS = 3
# The largest per-rank all-gather input, in bytes, that takes the gather inbox
# (gfx1250 SPX TP2/TP4); RCCL is faster above it. Each rank's inbox is 3 x
# world_size x this, plus a quarter for escape masks.
_GATHER_MAX = 8 << 20
# The same for partition pairs over 2-4 accelerators (TP4 / TP6 / TP8)
_PAIRS_GATHER_MAX = {4: 3 << 20, 6: 3 << 20, 8: 3 << 19}
# Where the group has the hier ring plane, per-rank inputs above this take the
# hier ring all-gather instead, and the gather inbox stops here (graph mode,
# either HIP_FORCE_DEV_KERNARG): the ring beats the forwarding gather inbox from
# 3 MB at TP4 (level at 2.75 MB) and from 2.25 MB at TP8, and RCCL from 2 MB at
# TP4 and 3 MB at TP8 (level at 2 and 4 MB, where RCCL has its best sizes). The
# gather slot is sized from this cutoff, and the TP8 inbox up to 256 KB depends
# on it: 1.75 MB slots measure fastest and steadiest; 1 MB slots cost 2-3 us
# there, and 1.5 / 2 MB 0.5-2 us, with the 8 senders' slots that far apart.
_PAIRS_RING_GATHER_FROM = {4: 11 << 18, 8: 7 << 18}
# Per-rank inputs above this take the gather inbox with pair forwarding
# (push_inbox.cuh, kPairForward): each piece enters every other accelerator once
# instead of twice, for a hop on the pair link. Up to these sizes the hop costs
# more than it saves (5-16% at 16-128 KB, 2-5% at TP4 512-640 KB); above, it is
# level at TP4 768 KB and 13-16% faster from 896 KB, and 13-35% at TP8 from
# 512 KB.
_PAIRS_GATHER_FORWARD_FROM = {4: 640 << 10, 8: 256 << 10}
# Per-rank inputs in (low, high] take the role-split gather inbox (push_inbox.cuh,
# kSplit: senders and receivers in blocks of their own, so no wave polls behind
# its own pushes). At TP8 it is 2-7% faster than the combined kernel at 48-96 KB;
# up to 32 KB it is level to 1% slower, and above 128 KB the extra blocks cost
# 10-26%. At TP4 it is level.
_PAIRS_GATHER_SPLIT = {8: (32 << 10, 128 << 10)}
# Partition pairs, world size: (inbox one-shot up to, inbox two-shot up to) bytes.
# Graph-mode crossovers against 1shot_push / 2shot_push_pairs, back to back and
# with a late rank and a GEMM before the all-reduce alike, and with either
# HIP_FORCE_DEV_KERNARG. Re-tune with the kernels.
_PAIRS_INBOX_RANGES = {
    4: (768 << 10, 3 << 19),
    6: (384 << 10, 2 << 20),
    8: (384 << 10, 3 << 20),
}
# Partition pairs across nodes (TP12 / TP16), world size: (inbox two-shot above,
# up to) bytes. Graph-mode crossovers against the table's picks, back to back
# and with a late rank alike: at TP16 the two-shot is 19-25% faster than
# 2shot_push_pairs at 320-512 KB; at TP12 8-32% faster from 896 KB to 4 MB
# (sizes that do not split into whole warp hunks per rank cost the push kernels
# most), but 1.5 MB (+6%) and 3 MB (level). The one-shot never wins here, and
# the gather inbox loses to RCCL outside a narrow band.
_FABRIC_PAIRS_INBOX_RANGES = {12: (768 << 10, 4 << 20), 16: (256 << 10, 512 << 10)}
# All-gather of partition pairs across nodes, world size: (gather inbox above,
# up to, hier ring all-gather above) per-rank bytes; RCCL takes the rest. Above
# _FABRIC_PAIRS_GATHER_FORWARD_FROM the gather inbox forwards through the pairs,
# so each piece enters every other accelerator once instead of twice. Graph-mode
# crossovers against the host's RCCL 2.32.3 on its fabric (MNNVL) path, either
# HIP_FORCE_DEV_KERNARG: up to 16 KB RCCL is 0.1-1 us faster than the inbox,
# whose floor is that of the inbox all-reduce (one store and one poll per peer).
# The plain inbox is 27-36% faster than RCCL at 20-32 KB at TP16, where RCCL
# switches protocol, and level to 3% at TP12. Above 32 KB the inbox forwards:
# up to 128 KB in its role-split form (_FABRIC_PAIRS_GATHER_SPLIT), 7-8%
# faster than the combined forwarding kernel and 4-9% faster than the plain
# inbox, level with RCCL to 10% faster (RCCL 0.2 us ahead at TP16 48 KB); above,
# where the split's extra blocks cost 8-28%, the combined kernel, 4-51% faster
# than the plain inbox and 16-32% faster than RCCL, up to 1.75 / 2 MB, where the
# hier ring all-gather takes over (forwarding 66.9 vs ring 85.6 us at TP16
# 1.75 MB, 93.9 vs 87.3 at 2 MB; 53.8 vs 66.2 at TP12 2 MB, 76.1 vs 71.9 at
# 2.5 MB). Up to 32 KB neither forwarding nor the split pays.
_FABRIC_PAIRS_GATHER = {
    12: (16 << 10, 2 << 20, 2 << 20),
    16: (16 << 10, 7 << 18, 7 << 18),
}
_FABRIC_PAIRS_GATHER_FORWARD_FROM = {12: 32 << 10, 16: 32 << 10}
_FABRIC_PAIRS_GATHER_SPLIT = {12: (32 << 10, 128 << 10), 16: (32 << 10, 128 << 10)}
# kGatherMaxRoles in push_inbox.cuh: the gather inbox's role-split form keeps a
# round count a role (senders, forwarders, receivers)
_GATHER_ROLES = 3
# kGatherEmpty in push_inbox.cuh, as an int32
_GATHER_EMPTY = 0x80000001 - (1 << 32)


def _is_partition_pair_group(group: ProcessGroup, device: torch.device) -> bool:
    """Whether ranks 2g, 2g + 1 of ``group`` are the two partitions of gfx1250
    accelerator g, over 2-4 accelerators (TP4 / TP6 / TP8, one node) or 6-8
    (TP12 / TP16, across nodes). Collective."""
    world_size = dist.get_world_size(group=group)
    return world_size in (4, 6, 8, 12, 16) and probe_dpx_pairs(group, device) == [
        [r, r + 1] for r in range(0, world_size, 2)
    ]


def default_on_gfx1250(group: ProcessGroup, device: torch.device) -> bool:
    """Whether carv2 is the default for this gfx1250 group: the measured
    layouts, SPX accelerators with 2 or 4 ranks on a single node, and partition
    pairs over 2-4 accelerators of a single node or 6-8 accelerators across
    nodes (the dispatch then admits only a single fabric clique). Collective."""
    world_size = dist.get_world_size(group=group)
    if world_size not in (2, 4, 6, 8, 12, 16):
        return False
    if not all(in_the_same_node_as(group, source_rank=0)):
        return world_size in (12, 16) and _is_partition_pair_group(group, device)
    if world_size in _INBOX_RANGES and probe_spx(group, device):
        return True
    return world_size <= 8 and _is_partition_pair_group(group, device)


class _Gfx1250Inbox:
    """The gfx1250 inbox one-shot / two-shot and all-gather (push_inbox.cuh),
    each on a buffer of its own.

    A rank's all-reduce inbox holds three rotating buffers of one slot per rank,
    then, with a two-shot range, one all-gather slot per rank. The gather inbox
    holds three rotating buffers of one slot per rank, armed with the empty
    marker, then their escape masks; it is not allocated without a gather range
    or with the custom all-gather off (SGLANG_USE_AITER_AG=0), and takes per-rank
    inputs above ``gather_min``, up to ``gather_max``; above
    ``gather_forward_from`` (partition pairs only) it forwards through the
    pairs, and in ``gather_split`` (low, high] it runs its role-split form. The
    two-shot takes the sizes above ``two_shot_min``, up to ``two_shot_max``, that
    the one-shot does not. Rounds are counted per wave of 32
    packs on this rank, so calls must run in order on one stream. Decisions depend
    on the size only, so every rank takes the same kernel.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        rank: int,
        world_size: int,
        one_shot_max: int,
        two_shot_max: int,
        gather_max: int = _GATHER_MAX,
        two_shot_min: int = 0,
        gather_min: int = 0,
        gather_forward_from: int = 0,
        gather_split: Tuple[int, int] = (0, 0),
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.one_shot_max = one_shot_max
        self.two_shot_min = two_shot_min
        self.two_shot_max = two_shot_max
        slot_bytes = max(one_shot_max, -(-two_shot_max // world_size))
        self.slot = _ceil_align(slot_bytes // _INBOX_PACK, _INBOX_WAVE)
        num_slots = _INBOX_BUFFERS * world_size + (world_size if two_shot_max else 0)
        self._buffer = SymmetricBuffer(
            group, device, num_slots * self.slot * _INBOX_PACK
        )
        self.inbox = [slab.data_ptr() for slab in self._buffer.slabs]
        self._gather_buffer: Optional[SymmetricBuffer] = None
        self.gather_min = gather_min
        self.gather_max = gather_max
        self.gather_forward_from = gather_forward_from
        self.gather_split = gather_split
        self.has_gather = gather_max > 0 and envs.SGLANG_USE_AITER_AG.get()
        if self.has_gather:
            self._init_gather(group, device, rank, world_size)
        self.rounds = torch.zeros(
            self.slot // _INBOX_WAVE, dtype=torch.int32, device=device
        )

    def _init_gather(
        self, group: ProcessGroup, device: torch.device, rank: int, world_size: int
    ) -> None:
        self.gather_slot = _ceil_align(self.gather_max // _INBOX_PACK, _INBOX_WAVE)
        # packs, then a 4-byte escape word a pack
        gather_slots = _INBOX_BUFFERS * world_size * self.gather_slot
        self._gather_buffer = SymmetricBuffer(
            group, device, gather_slots * (_INBOX_PACK + 4)
        )
        self.gather_inbox = [slab.data_ptr() for slab in self._gather_buffer.slabs]
        # arm the packs with kGatherEmpty (push_inbox.cuh); the escape words stay 0
        own = self._gather_buffer.slabs[rank][: gather_slots * _INBOX_PACK]
        own.view(torch.int32).fill_(_GATHER_EMPTY)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        # one round count a wave and role (kGatherMaxRoles in push_inbox.cuh)
        self.gather_rounds = torch.zeros(
            _GATHER_ROLES * self.gather_slot // _INBOX_WAVE,
            dtype=torch.int32,
            device=device,
        )

    def choose(self, nbytes: int) -> Optional[bool]:
        """None to leave the size to the push plane, else whether the two-shot."""
        if nbytes <= 0 or nbytes % _INBOX_PACK:
            return None
        if nbytes <= self.one_shot_max:
            return False
        if self.two_shot_min < nbytes <= self.two_shot_max:
            return True
        return None

    def all_reduce(self, input: torch.Tensor, two_shot: bool) -> torch.Tensor:
        # the two-shot writes the all-gather area, allocated only with a range
        assert not two_shot or self.two_shot_max
        # the kernels move 16-byte packs; choose() ignored the address, so that
        # every rank takes the same kernel
        if input.data_ptr() % _INBOX_PACK:
            input = input.clone()
        module = get_all_reduce_module(input.dtype, self.world_size)
        out = module.all_reduce_inbox(
            input, self.rounds, self.inbox, self.slot, self.rank, two_shot
        )
        return out if isinstance(out, torch.Tensor) else torch.from_dlpack(out)

    def all_gather(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        module = get_all_reduce_module(inp.dtype, self.world_size)
        nbytes = inp.numel() * inp.element_size()
        module.all_gather_inbox(
            inp,
            out,
            self.gather_rounds,
            self.gather_inbox,
            self.gather_slot,
            self.rank,
            0 < self.gather_forward_from < nbytes,
            self.gather_split[0] < nbytes <= self.gather_split[1],
        )

    def close(self) -> None:
        if self._gather_buffer is not None:
            self._gather_buffer.close()
        self._buffer.close()


def _is_gfx1250(device: torch.device) -> bool:
    index = device.index if device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx1250")


def _fused_rmsnorm_requested() -> bool:
    """Whether the server runs all-reduce fusion (--enable-rocm-allreduce-fusion)."""
    from sglang.srt.runtime_context import get_context, get_exec

    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().comm.enable_aiter_allreduce_fusion


# (JIT module, algorithm name, multicast) of one eager launch
_EagerPlan = Tuple["Module", str, bool]


class AllReduceChoice(NamedTuple):
    # None when ``use_ring``: ring_simple is not a kernel algo of the communicator
    algo: Optional[AllReduceAlgo]
    use_graph: bool = False
    use_multicast: bool = False
    # hier_2shot_push (ROCm gfx1250 DPX): a 2shot_push split into pair and cross
    # stages; ``algo`` is TWO_SHOT_PUSH
    use_hier: bool = False
    # ring_simple (ROCm gfx1250): RingSimpleAllReduce, not a kernel algo of the
    # shared communicator; ``algo`` is None. With ``use_hier`` too, it is
    # hier_ring_simple (partition pairs): HierRingSimpleAllReduce
    use_ring: bool = False


def choose_algo(
    config: AllReduceConfig, nbytes: int, *, can_use_graph: bool
) -> Optional[AllReduceChoice]:
    """The tuned algorithm for an all-reduce of ``nbytes``; None leaves it to NCCL."""
    # TODO: refactor this along with the config file
    heuristic = config.graph if can_use_graph else config.eager
    can_use_multicast = config.num_mc_blocks is not None
    if nbytes <= heuristic.one_shot_push_threshold:
        return AllReduceChoice(AllReduceAlgo.ONE_SHOT_PUSH)
    # the pair halves must stay whole 16 B vectors
    if nbytes % 32 == 0 and heuristic.hier_2shot_push.contains(nbytes):
        return AllReduceChoice(AllReduceAlgo.TWO_SHOT_PUSH, use_hier=True)
    if heuristic.hier_ring_simple.contains(nbytes):
        return AllReduceChoice(None, use_hier=True, use_ring=True)
    if nbytes <= heuristic.two_shot_push_threshold:
        return AllReduceChoice(AllReduceAlgo.TWO_SHOT_PUSH)
    if nbytes <= heuristic.one_shot_pull_threshold:
        return AllReduceChoice(AllReduceAlgo.ONE_SHOT_PULL, use_graph=can_use_graph)
    if can_use_multicast and heuristic.mc.contains(nbytes):
        return AllReduceChoice(AllReduceAlgo.TWO_SHOT_PULL, use_multicast=True)
    if nbytes <= heuristic.two_shot_pull_threshold:
        return AllReduceChoice(AllReduceAlgo.TWO_SHOT_PULL, use_graph=can_use_graph)
    if heuristic.ring_simple.contains(nbytes):
        return AllReduceChoice(None, use_ring=True)
    return None


class CustomAllReduceV2:
    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_size: Optional[int] = None,
        *,
        max_pull_size: Optional[int] = None,
        max_push_size: Optional[int] = None,
        max_pull_blocks: Optional[int] = None,
        max_push_blocks: Optional[int] = None,
        ring_simple_buffer_size: Optional[int] = None,
        hier_ring_simple_buffer_size: int = HIER_RING_SIMPLE_BUFFER_SIZE,
    ) -> None:
        """
        :param max_size: direction-agnostic memory cap. Each workspace is
                         sized to what the tuned config wants, clipped to
                         this bound. Defaults to
                         ``SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB`` (16 MB),
                         or the tuned config's ``default_max_size`` when that
                         is larger and the variable is unset.
        :param max_pull_size: explicit pull buffer size; overrides both
                              the tuned size and ``max_size``. ``0`` builds a
                              push-only instance.
        :param max_push_size: explicit per-slot push workspace size;
                              overrides both the tuned size and ``max_size``.
        :param max_pull_blocks: cap on the pull kernels' default launch width;
                                ``0`` builds a push-only instance.
        :param max_push_blocks: the push kernels' default launch width.
        :param ring_simple_buffer_size: FIFO bytes per channel of the ring
                                 all-reduce (``ring_simple``, where the tuned
                                 config enables it: ROCm gfx1250): two
                                 chunk-sized slices. Defaults to the tuned
                                 config's ``ring_simple_buffer_size``, else
                                 ``RING_SIMPLE_BUFFER_SIZE``.
        :param hier_ring_simple_buffer_size: bytes per FIFO (cross, pair-in,
                                 pair-out) of each channel of the ring
                                 all-reduce (``hier_ring_simple``, where the
                                 tuned config enables it and the group is
                                 made of partition pairs): two chunk-sized slices.

        ``SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB`` /
        ``SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB`` take the highest
        priority and override all of the size parameters above.
        """
        self.disabled = True
        if not can_use_custom_all_reduce_v2(group=group, device=device):
            return

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=self.group)
        self.world_size = dist.get_world_size(group=self.group)
        spx = _is_hip and _is_gfx1250(device) and probe_spx(group, device)
        # partition pairs over 2-4 accelerators take 2shot_push_pairs, which
        # derives each rank's accelerator from its rank
        self._partition_pairs = (
            _is_hip and _is_gfx1250(device) and _is_partition_pair_group(group, device)
        )
        base_config = get_all_reduce_config(self.world_size, spx=spx)
        if max_size is None:
            max_size = _DEFAULT_MAX_SIZE
            if not envs.SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB.is_set():
                max_size = max(max_size, base_config.default_max_size)
        if ring_simple_buffer_size is None:
            ring_simple_buffer_size = (
                base_config.ring_simple_buffer_size or RING_SIMPLE_BUFFER_SIZE
            )
        dpx_pairs, hier_max_bytes = None, 0
        hier_ring_pairs, hier_ring_slot_bytes = None, 0
        if _is_hip:
            base_config, dpx_pairs, hier_max_bytes = DpxHierAllReduce.plan(
                group=group,
                device=device,
                config=base_config,
                max_size=max_size,
                sizes_own_push=max_push_size is not None
                or max_pull_blocks == 0
                or _FORCE_PUSH_SIZE_KB is not None,
            )
            base_config, hier_ring_pairs, hier_ring_slot_bytes = (
                HierRingSimpleAllReduce.plan(
                    group=group,
                    device=device,
                    config=base_config,
                    buffer_size=hier_ring_simple_buffer_size,
                )
            )
        if max_pull_size is None:
            max_pull_size = min(base_config.max_pull_bytes, max_size)
        if max_push_size is None:
            max_push_size = min(base_config.max_push_bytes(self.world_size), max_size)
        if _FORCE_PULL_SIZE_KB is not None:
            max_pull_size = int(_FORCE_PULL_SIZE_KB) * 1024
        if _FORCE_PUSH_SIZE_KB is not None:
            max_push_size = int(_FORCE_PUSH_SIZE_KB) * 1024

        def force_thresholds(heuristic):
            # forced sizes bypass the tuned NCCL-crossover heuristics: lift
            # each direction's ceiling to the forced workspace capacity (the
            # clip() below only ever lowers thresholds)
            if _FORCE_PULL_SIZE_KB is not None:
                heuristic = heuristic._replace(two_shot_pull_threshold=max_pull_size)
            if _FORCE_PUSH_SIZE_KB is not None:
                heuristic = heuristic._replace(one_shot_push_threshold=max_push_size)
            return heuristic

        base_config = base_config._replace(
            graph=force_thresholds(base_config.graph),
            eager=force_thresholds(base_config.eager),
        )
        # Zero on either pull knob opts out of the pull half entirely: no
        # pull plane at all, and every pull algo disabled below by clipping
        # its threshold to 0. Push-only callers (the fused qk-norm instances)
        # take this path rather than allocating a placeholder buffer just to
        # satisfy a constructor.
        self._has_pull = max_pull_blocks != 0 and max_pull_size > 0
        self._max_pull_size = (
            _ceil_align(max(max_pull_size, _ALIGN_BYTES), _ALIGN_BYTES)
            if self._has_pull
            else 0
        )
        self._max_push_size = _ceil_align(
            max(max_push_size, _ALIGN_BYTES), _ALIGN_BYTES
        )
        self.max_size = max(self._max_pull_size, self._max_push_size)
        num_pull_blocks = base_config.num_pull_blocks
        num_push_blocks = base_config.num_push_blocks
        if max_pull_blocks:
            num_pull_blocks = max(min(num_pull_blocks, max_pull_blocks), 1)
        if max_push_blocks is not None:
            num_push_blocks = max(max_push_blocks, 1)
        self._eager_plan_cache: Dict[Tuple[int, torch.dtype], Optional[_EagerPlan]] = {}
        self.config = base_config.clip(
            max_push_bytes=self._max_push_size,
            max_pull_bytes=self._max_pull_size,
            world_size=self.world_size,
        )._replace(num_pull_blocks=num_pull_blocks, num_push_blocks=num_push_blocks)
        self.config, self._ring_slot_bytes = RingSimpleAllReduce.plan(
            self.config, ring_simple_buffer_size
        )
        self.forced_algo: Optional[AllReduceAlgo] = None
        # On a multi-node (MNNVL) group the symm-mem workspace plane works
        # across nodes, but graph zero-copy input registration (cudaIpc /
        # node-local VMM remap) does not — force eager pull inside graphs.
        # On ROCm the 2-shot graph path would store into peers' cached input
        # buffers, which XGMI does not keep coherent; stage through the
        # uncached workspace inside graphs instead.
        is_multinode = not all(in_the_same_node_as(group, source_rank=0))
        tms_cudagraph = envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        self._supports_graph_inputs = not (tms_cudagraph or is_multinode or _is_hip)
        # device-side pointer table: one row of world_size pointers per
        # graph-captured all-reduce input
        self._peer_ptr_table: torch.Tensor = torch.zeros(
            (_MAX_GRAPH_INPUTS, self.world_size),
            dtype=torch.uint64,
            device=self.device,
        )
        # fused 1shot all-reduce + RMSNorm (gfx1250 only): one tagged sum of
        # squares per 32-vector segment of a row
        self._rmsnorm_partials: Optional[torch.Tensor] = None
        if is_gfx1250_supported():
            self._rmsnorm_partials = torch.zeros(
                _FUSED_RMSNORM_PARTIALS, dtype=torch.int64, device=self.device
            )
        register_v2_push_slot_bytes(group, self._max_push_size)
        _lease = request_symm_workspace(
            group,
            device,
            WorkspaceRequest(
                owner="custom_all_reduce_v2",
                push_slot_bytes=self._max_push_size,
                pull_bytes=self._max_pull_size,
                semaphores=num_pull_blocks if self._has_pull else 0,
            ),
        )
        if _lease is None:
            return
        self._lease: WorkspaceLease = _lease
        if not _lease.has_multicast or not self._has_pull:
            self.config = self.config._replace(num_mc_blocks=None)
        self._hier: Optional[DpxHierAllReduce] = None
        if hier_max_bytes:
            self._hier = DpxHierAllReduce(
                group=group,
                device=device,
                rank=self.rank,
                world_size=self.world_size,
                pairs=dpx_pairs,
                max_bytes=hier_max_bytes,
                push_blocks=self.config.num_push_blocks,
            )
        self._ring: Optional[RingSimpleAllReduce] = None
        if self._ring_slot_bytes:
            self._ring = RingSimpleAllReduce(
                group=group,
                device=device,
                rank=self.rank,
                world_size=self.world_size,
                num_channels=self.config.num_ring_simple_channels,
                slot_bytes=self._ring_slot_bytes,
            )
        self._hier_ring: Optional[HierRingSimpleAllReduce] = None
        if hier_ring_slot_bytes:
            self._hier_ring = HierRingSimpleAllReduce(
                group=group,
                device=device,
                rank=self.rank,
                world_size=self.world_size,
                pairs=hier_ring_pairs,
                num_channels=self.config.num_ring_simple_channels,
                slot_bytes=hier_ring_slot_bytes,
            )
        self._inbox: Optional[_Gfx1250Inbox] = None
        # per-rank all-gather inputs above this take the hier ring all-gather
        self._ring_gather_from = 0
        if spx and not is_multinode and self.world_size in _INBOX_RANGES:
            self._inbox = _Gfx1250Inbox(
                group,
                device,
                self.rank,
                self.world_size,
                *_INBOX_RANGES[self.world_size],
            )
        elif (
            self._partition_pairs
            and not is_multinode
            and self.world_size in _PAIRS_INBOX_RANGES
        ):
            if self._hier_ring is not None and envs.SGLANG_USE_AITER_AG.get():
                self._ring_gather_from = _PAIRS_RING_GATHER_FROM.get(self.world_size, 0)
            self._inbox = _Gfx1250Inbox(
                group,
                device,
                self.rank,
                self.world_size,
                *_PAIRS_INBOX_RANGES[self.world_size],
                self._ring_gather_from or _PAIRS_GATHER_MAX[self.world_size],
                gather_forward_from=_PAIRS_GATHER_FORWARD_FROM.get(self.world_size, 0),
                gather_split=_PAIRS_GATHER_SPLIT.get(self.world_size, (0, 0)),
            )
        elif (
            self._partition_pairs
            and is_multinode
            and self.world_size in _FABRIC_PAIRS_INBOX_RANGES
        ):
            # all-reduce two-shot only; the all-gather splits over RCCL, the
            # gather inbox and the hier ring all-gather by size
            two_shot_min, two_shot_max = _FABRIC_PAIRS_INBOX_RANGES[self.world_size]
            gather_min, gather_max, ring_gather_from = _FABRIC_PAIRS_GATHER[
                self.world_size
            ]
            self._inbox = _Gfx1250Inbox(
                group,
                device,
                self.rank,
                self.world_size,
                0,
                two_shot_max,
                gather_max=gather_max,
                two_shot_min=two_shot_min,
                gather_min=gather_min,
                gather_forward_from=_FABRIC_PAIRS_GATHER_FORWARD_FROM[self.world_size],
                gather_split=_FABRIC_PAIRS_GATHER_SPLIT[self.world_size],
            )
            if self._hier_ring is not None and envs.SGLANG_USE_AITER_AG.get():
                self._ring_gather_from = ring_gather_from
        # only graph-input registration opens IPC handles
        self._ipc_manager: Optional[IPCManager] = (
            IPCManager() if self._supports_graph_inputs else None
        )
        self._vmm_graph_input_manager = VmmGraphInputManager(
            obj=self,
            group=self.group,
            rank=self.rank,
            world_size=self.world_size,
        )
        self._pending_graph_inputs: List[Tuple[int, int]] = []  # (data_ptr, nbytes)
        self._num_registered_rows = 0
        self._in_capture = False  # inside capture()
        if self._rmsnorm_partials is not None and _fused_rmsnorm_requested():
            # a build error stops every rank here, not one rank mid-collective
            for dtype in (torch.bfloat16, torch.float16):
                get_all_reduce_rmsnorm_module(dtype, self.world_size)
        self.disabled = False

    @cached_property
    def obj(self) -> Communicator:
        obj = self._lease.get_communicator(
            push_blocks=self.config.num_push_blocks,
            pull_blocks=self.config.num_pull_blocks if self._has_pull else None,
        )
        if self.config.num_mc_blocks is not None:
            obj.set_pull_multicast_blocks(self.config.num_mc_blocks)
        return obj

    @property
    def config(self) -> AllReduceConfig:
        return self._config

    @config.setter
    def config(self, config: AllReduceConfig) -> None:
        # the cached eager launches were chosen under the old table
        self._config = config
        self._eager_plan_cache.clear()

    @cached_property
    def has_multicast(self) -> bool:
        return self._lease.has_multicast

    # ------------------------------------------------------------------
    # Algo selection
    # ------------------------------------------------------------------

    def uncap_pull_thresholds(self) -> None:
        """Raise the 2-shot ceiling to the workspace capacity.

        The tuned config caps ``2shot_pull`` at the size where NCCL takes
        over; benchmarks and tests that must keep every sweep size on the
        custom-AR path can lift that cap up to ``max_pull_size``.

        NOTE: This is a test-only API
        """

        if not self._has_pull:
            return

        def uncap(heuristic):
            return heuristic._replace(two_shot_pull_threshold=self._max_pull_size)

        self.config = self.config._replace(
            graph=uncap(self.config.graph),
            eager=uncap(self.config.eager),
        )

    def _zero_copy_inputs(self) -> bool:
        """Inside capture(), on a group whose graph inputs are registered by pointer."""
        return self._in_capture and self._supports_graph_inputs

    def _can_use_graph(self) -> bool:
        return (
            self._zero_copy_inputs()
            and not is_in_tc_piecewise_cuda_graph()
            and torch.cuda.is_current_stream_capturing()
        )

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        """Check if the input tensor is suitable for custom all-reduce."""
        if self.disabled:
            return False
        if inp.dtype not in SUPPORTED_DTYPES:
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        if self.forced_algo is not None:
            return inp_size <= self.max_size
        if not self._zero_copy_inputs():
            return self._eager_plan(inp_size, inp.dtype) is not None
        return (
            choose_algo(self.config, inp_size, can_use_graph=self._can_use_graph())
            is not None
        )

    def _eager_plan(self, nbytes: int, dtype: torch.dtype):
        """The launch an eager all-reduce of this size takes, resolved once."""
        key = (nbytes, dtype)
        if key not in self._eager_plan_cache:
            choice = choose_algo(self.config, nbytes, can_use_graph=False)
            if choice is None:
                self._eager_plan_cache[key] = None
            elif choice.use_hier and choice.use_ring:
                # runs over its own hier ring plane
                self._eager_plan_cache[key] = (None, "hier_ring_simple", False)
            elif choice.use_hier:
                # runs over the pair and cross planes, not one module
                self._eager_plan_cache[key] = (None, "hier_2shot_push", False)
            elif choice.use_ring:
                # runs over its own ring plane
                self._eager_plan_cache[key] = (None, "ring_simple", False)
            else:
                algo_name = choice.algo.algo_name
                if self._partition_pairs and choice.algo == AllReduceAlgo.TWO_SHOT_PUSH:
                    algo_name = "2shot_push_pairs"
                self._eager_plan_cache[key] = (
                    get_all_reduce_module(dtype, self.world_size),
                    algo_name,
                    choice.use_multicast,
                )
        return self._eager_plan_cache[key]

    # ------------------------------------------------------------------
    # All-reduce
    # ------------------------------------------------------------------

    def uses_one_shot_push(self, nbytes: int) -> bool:
        """Use the normal algorithm policy, including explicit overrides."""
        if self.disabled or nbytes <= 0 or nbytes % 16 or nbytes > self._max_push_size:
            return False
        if self.forced_algo is not None:
            return self.forced_algo == AllReduceAlgo.ONE_SHOT_PUSH
        choice = choose_algo(self.config, nbytes, can_use_graph=self._can_use_graph())
        return choice is not None and choice.algo == AllReduceAlgo.ONE_SHOT_PUSH

    def uses_two_shot_push(self, nbytes: int) -> bool:
        if self.disabled or nbytes <= 0 or nbytes % 16:
            return False
        if self.forced_algo is not None:
            return self.forced_algo == AllReduceAlgo.TWO_SHOT_PUSH
        choice = choose_algo(self.config, nbytes, can_use_graph=self._can_use_graph())
        return choice is not None and choice.algo == AllReduceAlgo.TWO_SHOT_PUSH

    # ------------------------------------------------------------------
    # All-gather (gfx1250 SPX and partition pairs): the hooks
    # GroupCoordinator._all_gather_into_tensor calls on a communicator that has them
    # ------------------------------------------------------------------

    def _gather_inbox(self, nbytes: int) -> bool:
        inbox = self._inbox
        return (
            inbox is not None
            and inbox.has_gather
            and inbox.gather_min < nbytes <= inbox.gather_max
        )

    def should_custom_ag(self, inp: torch.Tensor) -> bool:
        # Every rank must decide the same way, so this looks at size and layout
        # only, never at addresses.
        if self.disabled or inp.dtype not in SUPPORTED_DTYPES:
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes <= 0 or nbytes % _INBOX_PACK or not inp.is_contiguous():
            return False
        if self._gather_inbox(nbytes):
            return True
        return 0 < self._ring_gather_from < nbytes

    def all_gather_unreg(
        self, inp: torch.Tensor, out: torch.Tensor, dim: int = 0
    ) -> torch.Tensor:
        assert dim == 0, "carv2 gathers along dim 0"
        assert out.is_contiguous()
        assert out.numel() == self.world_size * inp.numel()
        # the kernels move 16-byte packs
        if inp.data_ptr() % _INBOX_PACK:
            inp = inp.clone()
        dst = out if out.data_ptr() % _INBOX_PACK == 0 else torch.empty_like(out)
        if self._gather_inbox(inp.numel() * inp.element_size()):
            self._inbox.all_gather(inp, dst)
        else:
            self._hier_ring.all_gather(inp, dst)
        if dst is not out:
            out.copy_(dst)
        return out

    # graph inputs are not registered on ROCm: capture takes the same kernel
    all_gather_reg = all_gather_unreg

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor:
        nbytes = input.numel() * input.element_size()
        if self._inbox is not None and self.forced_algo is None:
            two_shot = self._inbox.choose(nbytes)
            if two_shot is not None:
                return self._inbox.all_reduce(input, two_shot)
        if (
            self.forced_algo is None
            and not self._zero_copy_inputs()
            and not _KERNEL_API_LOG_LEVEL
        ):
            plan = self._eager_plan(nbytes, input.dtype)
            assert plan is not None, f"No config for {nbytes = }"
            module, algo_name, use_multicast = plan
            if module is None:
                staged = {
                    "ring_simple": self._ring,
                    "hier_ring_simple": self._hier_ring,
                }.get(algo_name, self._hier)
                return staged.all_reduce(input)
            out = module.all_reduce(self.obj, input, algo_name, None, use_multicast)
            return out if isinstance(out, torch.Tensor) else torch.from_dlpack(out)
        if self.forced_algo is not None:
            # TODO: enhance this override pattern
            algo = self.forced_algo
            use_graph = self._can_use_graph() and not algo.is_push()
            use_multicast = use_hier = use_ring = False
        else:
            choice = choose_algo(
                self.config, nbytes, can_use_graph=self._can_use_graph()
            )
            assert choice is not None, f"No algorithm for {nbytes = }"
            algo, use_graph, use_multicast, use_hier, use_ring = choice
        if use_hier and use_ring:
            return self._hier_ring.all_reduce(input)
        if use_hier:
            return self._hier.all_reduce(input)
        if use_ring:
            return self._ring.all_reduce(input)
        graph_row = self._allocate_graph_row(input, nbytes) if use_graph else None
        return custom_all_reduce(
            self.obj,
            input,
            algo=algo,
            graph_params=graph_row,
            use_multicast=use_multicast,
        )

    def fused_allreduce_rmsnorm(
        self,
        input: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """All-reduce ``input``, add ``residual`` and RMSNorm the sum.

        Returns ``(output, residual_out)``, or None outside gfx1250 or when the
        all-reduce would not take the push plane; the caller then all-reduces
        and norms separately. Up to ``_FUSED_RMSNORM_1SHOT_MAX_BYTES`` the
        fused 1shot_push runs, above it the fused 2shot_push, whichever push
        algorithm the plain all-reduce would take. At the world sizes in
        ``_FUSED_RMSNORM_SMALL_TP_1SHOT_MAX_BYTES`` only the fused 1shot_push
        runs, up to that size.
        """
        # _rmsnorm_partials is allocated on gfx1250 only
        if self.disabled or self._rmsnorm_partials is None or input.dim() != 2:
            return None
        # the kernel is not a registered op, so compiled and piecewise-graph
        # regions take the unfused all-reduce op
        if torch.compiler.is_compiling() or is_in_tc_piecewise_cuda_graph():
            return None
        if input.dtype not in (torch.bfloat16, torch.float16):
            return None
        if residual.shape != input.shape or residual.dtype != input.dtype:
            return None
        if weight.dtype != input.dtype or weight.shape != input.shape[1:]:
            return None
        if not (
            input.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
        ):
            return None
        num_rows, hidden = input.shape
        row_bytes = hidden * input.element_size()
        # the kernel holds a row in one 1024-thread block, 4 vectors per thread
        if num_rows == 0 or row_bytes % 16 or row_bytes > 1024 * 4 * 16:
            return None
        # the kernel moves 16-byte vectors; the route ignores addresses, so that
        # every rank takes the same kernel
        input, residual, weight = (
            t if t.data_ptr() % 16 == 0 else t.clone()
            for t in (input, residual, weight)
        )
        nbytes = num_rows * row_bytes
        if self.forced_algo is not None:
            algo = self.forced_algo
        else:
            choice = choose_algo(
                self.config, nbytes, can_use_graph=self._can_use_graph()
            )
            # hier_2shot_push also reports TWO_SHOT_PUSH; on partition pairs its
            # pair + cross stages beat the flat 2shot_push this kernel runs
            if choice is None or choice.use_hier or choice.algo is None:
                return None
            if not choice.algo.is_push():
                return None
            small_tp_max = _FUSED_RMSNORM_SMALL_TP_1SHOT_MAX_BYTES.get(self.world_size)
            if small_tp_max is not None:
                if nbytes > small_tp_max:
                    return None
                algo = AllReduceAlgo.ONE_SHOT_PUSH
            elif nbytes <= _FUSED_RMSNORM_1SHOT_MAX_BYTES:
                algo = AllReduceAlgo.ONE_SHOT_PUSH
            else:
                algo = AllReduceAlgo.TWO_SHOT_PUSH
        if algo == AllReduceAlgo.ONE_SHOT_PUSH:
            # a slot holds a rank's whole input; a partial per 512-byte segment
            segments = -(-row_bytes // 512)
            if nbytes > self._max_push_size:
                return None
            if num_rows * segments > self._rmsnorm_partials.numel():
                return None
            return custom_all_reduce_rmsnorm(
                self.obj, input, residual, weight, eps, algo, self._rmsnorm_partials
            )
        if algo != AllReduceAlgo.TWO_SHOT_PUSH:
            return None
        # a slot holds the partial and the reduced copy of each rank's rows
        rows_per_rank = -(-num_rows // self.world_size)
        if 2 * rows_per_rank * row_bytes > self._max_push_size:
            return None
        return custom_all_reduce_rmsnorm(self.obj, input, residual, weight, eps, algo)

    def _allocate_graph_row(self, input: torch.Tensor, nbytes: int) -> torch.Tensor:
        index = self._num_registered_rows + len(self._pending_graph_inputs)
        assert index < _MAX_GRAPH_INPUTS, "Graph input table overflow"
        self._pending_graph_inputs.append((input.data_ptr(), nbytes))
        return self._peer_ptr_table[index]

    # ------------------------------------------------------------------
    # CUDA-graph input registration
    # ------------------------------------------------------------------

    @contextmanager
    def capture(self):
        if self.disabled:
            yield
            return
        # Build the communicator (a JIT compile) at startup, not mid-serving.
        self.obj
        self._in_capture = True
        try:
            yield
        finally:
            self._in_capture = False
        assert not torch.cuda.is_current_stream_capturing(), (
            "Cannot register graph inputs while capturing CUDA graph"
        )
        self._register_graph_inputs()

    def _register_graph_inputs(self) -> None:
        if not self._pending_graph_inputs:
            return
        first_ptr = self._pending_graph_inputs[0][0]
        if is_vmm_pointer(first_ptr):
            # calls back into get_graph_capture_bases / register_peer_mapped_inputs
            self._vmm_graph_input_manager.register_graph_inputs()
        else:
            self._register_graph_inputs_ipc()

    def _register_graph_inputs_ipc(self) -> None:
        """Register graph capture inputs via cudaIpc handles.

        This is the fast path for cudaMalloc-backed allocations. Fails on
        VMM pointers (expandable_segments), which use the VMM path instead.
        """
        assert self._ipc_manager is not None
        ptrs = [ptr for ptr, _ in self._pending_graph_inputs]
        handles = self._ipc_manager.batch_get_handles(ptrs)
        local = [(list(handle), int(offset)) for handle, offset in handles]
        gathered: List[Optional[list]] = [None] * self.world_size
        dist.all_gather_object(gathered, local, group=self.group)
        ptrs_per_rank: List[List[int]] = []
        for rank, remote in enumerate(gathered):
            if rank == self.rank:
                ptrs_per_rank.append(ptrs)
            else:
                ptrs_per_rank.append(list(self._ipc_manager.batch_open_handles(remote)))
        peer_ptrs = [
            [ptrs_per_rank[rank][i] for rank in range(self.world_size)]
            for i in range(len(ptrs))
        ]
        self.register_peer_mapped_inputs(peer_ptrs)

    def get_graph_capture_bases(self):
        """VMM base allocations of pending graph inputs (VmmGraphInputManager hook)."""
        return compute_graph_capture_bases(self._pending_graph_inputs)

    # NOTE: also used in cuda_vmm_utils.py
    def register_peer_mapped_inputs(self, peer_ptrs: List[List[int]]) -> None:
        """Write per-input peer pointers into the device-side pointer table."""
        assert len(peer_ptrs) == len(self._pending_graph_inputs)
        count = len(peer_ptrs)
        rows = torch.tensor(peer_ptrs, dtype=torch.uint64, device=self.device)
        self._peer_ptr_table[
            self._num_registered_rows : self._num_registered_rows + count
        ].copy_(rows)
        # the rows must be visible before any (PDL-chained) graph replay
        torch.cuda.synchronize()
        self._num_registered_rows += count
        self._pending_graph_inputs.clear()

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def close(self) -> None:
        # the storage belongs to the symmetric workspace, which frees it collectively
        if not self.disabled and "obj" in self.__dict__:
            if self._ipc_manager is not None:
                self._ipc_manager.destroy()
            del self.obj  # drop the pointer holder before the workspace tensors
        if not self.disabled and self._hier is not None:
            self._hier.close()
            self._hier = None
        if not self.disabled and self._ring is not None:
            self._ring.close()
            self._ring = None
        if not self.disabled and self._hier_ring is not None:
            self._hier_ring.close()
            self._hier_ring = None
        if not self.disabled and self._inbox is not None:
            self._inbox.close()
            self._inbox = None
        if hasattr(self, "_vmm_graph_input_manager"):
            self._vmm_graph_input_manager.close()

    def __del__(self):
        self.close()


def can_use_custom_all_reduce_v2(
    group: ProcessGroup,
    device: torch.device,
) -> bool:
    if _is_hip:
        from sglang.srt.utils.hip_vmm_utils import (
            MIN_HIP_VERSION,
            hip_runtime_version,
        )

        version = hip_runtime_version()
        if version[:2] < MIN_HIP_VERSION:
            logger.warning(
                "CustomAllReduceV2 is disabled: HIP runtime %s is older than %s, "
                "the oldest it is validated on.",
                ".".join(map(str, version)),
                ".".join(map(str, MIN_HIP_VERSION)),
            )
            return False
    supported = get_supported_world_sizes()
    if dist.get_world_size(group=group) not in supported:
        return False
    if not all(in_the_same_node_as(group, source_rank=0)):
        if _is_hip:
            from .gfx1250_fabric import probe_fabric_clique

            # NVML cliques do not exist on ROCm; only a gfx1250 UALink fabric
            # clique can host a multi-node workspace
            return probe_fabric_clique(group, device)
        return is_one_nvlink_clique(group, device)
    full_nvlink = can_use_custom_all_reduce_with_nvlink(
        group=group,
        device=device,
        supported_world_size=list(supported),
        cls_name="CustomAllReduceV2",
    )
    return full_nvlink is True
