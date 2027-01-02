"""Hand-tuned dispatch configs for the JIT custom all-reduce (v2).

Thresholds and block counts come from sweeps of
``test/registered/kernels/benchmark/communication/bench_custom_all_reduce.py``
on the listed GPUs; ``get_all_reduce_config`` picks the table for the current
arch and world size.
"""

import os
from functools import cache
from typing import NamedTuple, Optional

import torch

KB, MB = 1024, 1024 * 1024


class Range(NamedTuple):
    min_bytes: int
    max_bytes: int

    def contains(self, nbytes: int) -> bool:
        return self.min_bytes <= nbytes <= self.max_bytes

    def clip(self, max_bytes: int) -> "Range":
        return Range(
            min(self.min_bytes, max_bytes),
            min(self.max_bytes, max_bytes),
        )


class Heuristic(NamedTuple):
    """Self-contained algo ranges for one dispatch context (graph or eager).

    Eight algos are tried in order of preference (fastest first):
      1. ``1shot_push``:    nbytes <= ``one_shot_push_threshold``
      2. ``hier_2shot_push``: nbytes in ``hier_2shot_push.min_bytes..max_bytes``
                            (only when the group is made of DPX pairs)
      3. ``hier_ring_simple``: nbytes in ``hier_ring_simple.min_bytes..max_bytes``
                            (only when the group is made of partition pairs)
      4. ``2shot_push``:    nbytes <= ``two_shot_push_threshold``
      5. ``1shot_pull``:    nbytes <= ``one_shot_pull_threshold``
      6. ``2shot_pull`` mc: nbytes in ``mc.min_bytes..mc.max_bytes``
                            (only when multicast is enabled at runtime)
      7. ``2shot_pull``:    nbytes <= ``two_shot_pull_threshold``
      8. ``ring_simple``:   nbytes in ``ring_simple.min_bytes..max_bytes``
    Above all of these, the caller falls back to NCCL.

    Setting two adjacent thresholds equal effectively disables the middle
    algo; leaving ``mc`` / ``two_shot_push_threshold`` / ``hier_2shot_push``
    / ``hier_ring_simple`` / ``ring_simple`` at the default disables that algo.

    The field order below is the positional layout of the table rows
    (``1shot_push, 1shot_pull, 2shot_pull, mc``); ``two_shot_push_threshold``
    is set by keyword, see ``_sm100_configs``.
    """

    one_shot_push_threshold: int
    one_shot_pull_threshold: int
    two_shot_pull_threshold: int
    mc: Range = Range(0, 0)  # default: multicast disabled in this context
    two_shot_push_threshold: int = 0  # default: 2shot_push disabled
    hier_2shot_push: Range = Range(0, 0)  # default: hier_2shot_push disabled
    ring_simple: Range = Range(0, 0)  # default: ring_simple disabled
    hier_ring_simple: Range = Range(0, 0)  # default: hier_ring_simple disabled

    def max_push_bytes(self, world_size: int) -> int:
        """Per-slot push plane bytes this heuristic needs."""
        return max(
            self.one_shot_push_threshold,
            two_shot_push_slot_bytes(self.two_shot_push_threshold, world_size),
        )

    @property
    def max_pull_bytes(self) -> int:
        # The pull workspace hosts every pull-variant kernel, so it has to
        # fit whichever variant runs at the largest size.
        return max(
            self.one_shot_pull_threshold,
            self.two_shot_pull_threshold,
            self.mc.max_bytes,
        )

    def clip(
        self, *, max_push_bytes: int, max_pull_bytes: int, world_size: int
    ) -> "Heuristic":
        return Heuristic(
            one_shot_push_threshold=min(self.one_shot_push_threshold, max_push_bytes),
            one_shot_pull_threshold=min(self.one_shot_pull_threshold, max_pull_bytes),
            two_shot_pull_threshold=min(self.two_shot_pull_threshold, max_pull_bytes),
            mc=self.mc.clip(max_pull_bytes),
            two_shot_push_threshold=min(
                self.two_shot_push_threshold,
                two_shot_push_max_bytes(max_push_bytes, world_size),
            ),
            # sized by its own range, outside the push slots
            hier_2shot_push=self.hier_2shot_push,
            # stream through their own FIFOs, so no workspace bounds them
            ring_simple=self.ring_simple,
            hier_ring_simple=self.hier_ring_simple,
        )


def two_shot_push_slot_bytes(nbytes: int, world_size: int) -> int:
    """A 2shot_push slot holds a partial half and a gathered half of one
    ``ceil(nbytes / world_size)`` chunk, in 16 B vectors."""
    return 32 * -(-nbytes // (16 * world_size))


def two_shot_push_max_bytes(slot_bytes: int, world_size: int) -> int:
    """Inverse of ``two_shot_push_slot_bytes``: the largest tensor a slot fits."""
    return world_size * 16 * (slot_bytes // 32)


class AllReduceConfig(NamedTuple):
    """All tuning knobs for a single (arch, world_size).

    The two ``Heuristic`` entries describe the size crossover for each
    dispatch context (CUDA-graph capture vs eager). Block-count knobs apply
    to the kernel grid:
      - ``num_push_blocks``: 1shot / 2shot push grid
      - ``num_pull_blocks``: 1shot_pull (any mode) and non-mc 2shot_pull
      - ``num_mc_blocks``  : mc 2shot_pull; ``None`` disables multicast
      - ``num_ring_simple_channels``: ring_simple and hier_ring_simple grid,
                             one channel (ring) per block

    ``default_max_size`` raises the workspace cap (``max_size``) to what the
    table needs when neither the caller nor
    ``SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB`` sets it; 0 keeps the default.
    ``ring_simple_buffer_size`` is the ring_simple FIFO bytes per channel when
    the caller doesn't pass one; 0 keeps ``RING_SIMPLE_BUFFER_SIZE``.
    """

    graph: Heuristic
    eager: Heuristic
    num_push_blocks: int
    num_pull_blocks: int
    num_mc_blocks: Optional[int]
    num_ring_simple_channels: int = 0
    default_max_size: int = 0
    ring_simple_buffer_size: int = 0

    def max_push_bytes(self, world_size: int) -> int:
        return max(
            self.graph.max_push_bytes(world_size),
            self.eager.max_push_bytes(world_size),
        )

    @property
    def max_pull_bytes(self) -> int:
        return max(self.graph.max_pull_bytes, self.eager.max_pull_bytes)

    def clip(self, **kwargs) -> "AllReduceConfig":
        return self._replace(
            graph=self.graph.clip(**kwargs), eager=self.eager.clip(**kwargs)
        )


def _pack_heuristic(*args) -> Heuristic:
    arg_list: list = [int(p) if isinstance(p, float) else p for p in args]
    return Heuristic(*arg_list)


# SM100 (Blackwell, B200/B300/GB200). Tuned on B200 (148 SMs); world 16 on GB200;
# the 2shot_push rows (world 4 / 8) on B300.
@cache
def _sm100_configs(num_sm: int) -> dict[int, AllReduceConfig]:
    mc_blocks = {5: 64, 6: 48, 7: 48, 8: 32, 16: 32}

    def config(
        world_size: int, *, graph: tuple, eager: tuple, two_shot_push: int = 0
    ) -> AllReduceConfig:
        return AllReduceConfig(
            graph=_pack_heuristic(*graph)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            eager=_pack_heuristic(*eager)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            num_push_blocks=num_sm,
            num_pull_blocks=num_sm if world_size == 2 else 96,
            num_mc_blocks=mc_blocks.get(world_size),
        )

    return {
        2: config(
            2,
            graph=(8.000 * MB, 32.00 * MB, 128.0 * MB),
            eager=(16.00 * MB, 128.0 * MB, 128.0 * MB),
        ),
        3: config(
            3,
            graph=(4.000 * MB, 4.000 * MB, 128.0 * MB),
            eager=(8.000 * MB, 8.000 * MB, 32.00 * MB),
        ),
        4: config(
            4,
            graph=(0.625 * MB, 0.625 * MB, 128.0 * MB),
            eager=(0.625 * MB, 0.625 * MB, 32.00 * MB),
            two_shot_push=8 * MB,
        ),
        5: config(
            5,
            graph=(1.500 * MB, 1.500 * MB, 128.0 * MB),
            eager=(2.000 * MB, 2.000 * MB, 32.00 * MB, Range(0, 32 * MB)),
        ),
        6: config(
            6,
            graph=(1.000 * MB, 1.000 * MB, 128.0 * MB),
            eager=(1.250 * MB, 1.250 * MB, 64.00 * MB, Range(0, 64 * MB)),
        ),
        7: config(
            7,
            graph=(0.625 * MB, 0.625 * MB, 128.0 * MB),
            eager=(1.000 * MB, 1.000 * MB, 64.00 * MB, Range(0, 64 * MB)),
        ),
        8: config(
            8,
            graph=(256 * KB, 256 * KB, 128.0 * MB, Range(8 * MB, 128 * MB)),
            eager=(256 * KB, 256 * KB, 128.0 * MB, Range(0, 128 * MB)),
            two_shot_push=8 * MB,
        ),
        16: config(
            16,
            graph=(0.250 * MB, 0.250 * MB, 128.0 * MB, Range(256 * KB, 128 * MB)),
            eager=(0.250 * MB, 0.250 * MB, 128.0 * MB, Range(256 * KB, 128 * MB)),
        ),
    }


# SM107 (Rubin, VR). World 2 / 4 / 8 / 16 tuned on VR;
@cache
def _sm107_configs(num_sm: int) -> dict[int, AllReduceConfig]:
    mc_blocks = {4: 128, 5: 128, 6: 128, 7: 128, 8: 96, 16: 32}

    def config(
        world_size: int, *, graph: tuple, eager: tuple, two_shot_push: int = 0
    ) -> AllReduceConfig:
        return AllReduceConfig(
            graph=_pack_heuristic(*graph)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            eager=_pack_heuristic(*eager)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            num_push_blocks=num_sm,
            num_pull_blocks=min(192, num_sm),
            num_mc_blocks=mc_blocks.get(world_size),
        )

    return {
        2: config(
            2,
            graph=(128.0 * MB, 128.0 * MB, 128.0 * MB),
            eager=(128.0 * MB, 128.0 * MB, 128.0 * MB),
        ),
        3: config(
            3,
            graph=(19.625 * MB, 19.625 * MB, 128.0 * MB),
            eager=(39.188 * MB, 39.188 * MB, 128.0 * MB),
        ),
        4: config(
            4,
            graph=(1.000 * MB, 1.000 * MB, 128.0 * MB),
            eager=(1.000 * MB, 1.000 * MB, 128.0 * MB, Range(9.812 * MB, 128 * MB)),
            two_shot_push=16 * MB,
        ),
        5: config(
            5,
            graph=(6.938 * MB, 6.938 * MB, 128.0 * MB, Range(6.938 * MB, 128 * MB)),
            eager=(6.938 * MB, 6.938 * MB, 128.0 * MB, Range(6.938 * MB, 128 * MB)),
        ),
        6: config(
            6,
            graph=(4.875 * MB, 4.875 * MB, 128.0 * MB, Range(4.875 * MB, 128 * MB)),
            eager=(4.875 * MB, 4.875 * MB, 128.0 * MB, Range(4.875 * MB, 128 * MB)),
        ),
        7: config(
            7,
            graph=(3.438 * MB, 3.438 * MB, 128.0 * MB, Range(3.438 * MB, 128 * MB)),
            eager=(3.438 * MB, 3.438 * MB, 128.0 * MB, Range(3.438 * MB, 128 * MB)),
        ),
        8: config(
            8,
            graph=(384 * KB, 384 * KB, 128.0 * MB, Range(2.438 * MB, 128 * MB)),
            eager=(384 * KB, 384 * KB, 128.0 * MB, Range(2.438 * MB, 128 * MB)),
            two_shot_push=16 * MB,
        ),
        16: config(
            16,
            graph=(256 * KB, 256 * KB, 128.0 * MB, Range(832 * KB, 128 * MB)),
            eager=(256 * KB, 256 * KB, 128.0 * MB, Range(832 * KB, 128 * MB)),
            two_shot_push=16 * MB,
        ),
    }


# SM90 (Hopper, H100/H200). Tuned on 8x H200 (132 SMs, NVLS multicast); every
# cutoff is the last swept size its algorithm won, in graph and eager mode.
@cache
def _sm90_configs(num_sm: int) -> dict[int, AllReduceConfig]:
    def config(
        world_size: int, *, graph: tuple, eager: tuple, two_shot_push: int
    ) -> AllReduceConfig:
        return AllReduceConfig(
            graph=_pack_heuristic(*graph)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            eager=_pack_heuristic(*eager)._replace(
                two_shot_push_threshold=two_shot_push
            ),
            num_push_blocks=num_sm,
            num_pull_blocks=64,
            num_mc_blocks=None if world_size < 4 else 128 // world_size,
        )

    return {
        2: config(
            2,
            graph=(2.000 * MB, 128.0 * MB, 128.0 * MB),
            eager=(2.000 * MB, 64.00 * MB, 64.00 * MB),
            two_shot_push=16 * MB,
        ),
        3: config(
            3,
            graph=(256.0 * KB, 256.0 * KB, 64.00 * MB),
            eager=(256.0 * KB, 256.0 * KB, 12.00 * MB),
            two_shot_push=16 * MB,
        ),
        4: config(
            4,
            graph=(128.0 * KB, 128.0 * KB, 64.00 * MB),
            eager=(128.0 * KB, 128.0 * KB, 12.00 * MB, Range(0, 32 * MB)),
            two_shot_push=16 * MB,
        ),
        5: config(
            5,
            graph=(128.0 * KB, 128.0 * KB, 32.00 * MB, Range(0, 32 * MB)),
            eager=(128.0 * KB, 128.0 * KB, 12.00 * MB, Range(0, 32 * MB)),
            two_shot_push=8 * MB,
        ),
        6: config(
            6,
            graph=(128.0 * KB, 128.0 * KB, 24.00 * MB, Range(0, 32 * MB)),
            eager=(128.0 * KB, 128.0 * KB, 16.00 * MB, Range(0, 32 * MB)),
            two_shot_push=8 * MB,
        ),
        7: config(
            7,
            graph=(128.0 * KB, 128.0 * KB, 16.00 * MB, Range(0, 32 * MB)),
            eager=(128.0 * KB, 128.0 * KB, 12.00 * MB, Range(0, 32 * MB)),
            two_shot_push=6 * MB,
        ),
        8: config(
            8,
            graph=(64.00 * KB, 64.00 * KB, 32.00 * MB, Range(0, 64 * MB)),
            eager=(64.00 * KB, 64.00 * KB, 16.00 * MB, Range(0, 64 * MB)),
            two_shot_push=2 * MB,
        ),
    }


# ROCm (MI350X / gfx950). Block counts tuned at TP2/4/6/8; the thresholds are
# still the conservative default.
@cache
def _rocm_configs(num_sm: int) -> dict[int, AllReduceConfig]:
    default = AllReduceConfig(
        graph=Heuristic(1 * MB, 1 * MB, 16 * MB),
        eager=Heuristic(1 * MB, 1 * MB, 16 * MB),
        num_push_blocks=num_sm,
        # each pull block runs its own cross-GPU barrier: 32 blocks are 40-65%
        # faster than one per CU at TP8 from 1 MB, and within a few % of the
        # best grid at TP2/4/6
        num_pull_blocks=32,
        num_mc_blocks=None,
    )
    return {world_size: default for world_size in range(2, 9)}


# ROCm gfx1250. Every size up to 4 GB stays on carv2: 1shot_push, then
# 2shot_push, then ring_simple. The 2shot_push and ring_simple cutoffs are the
# last size each won (graph, bf16, median of 3, back to back, TP2-8).
# 1shot_push wins back to back up to 256 KB-8 MB, but stops at 64 KB: with a
# late rank and a GEMM before the all-reduce, as in serving, 2shot_push wins
# from 128 KB, and at TP8 a 256 KB cutoff cost DeepSeek-V4-Flash 18% of its C16
# decode throughput. Pull stays off: it lost at every measured size.
@cache
def _rocm_gfx1250_configs(
    num_sm: int, dev_kernarg: bool = False, spx: bool = False
) -> dict[int, AllReduceConfig]:
    def config(
        one_shot: int, two_shot_push: int, hier_ring_from: int = 0
    ) -> AllReduceConfig:
        # 4 GB keeps every dtype's element count in 32 bits
        ring = Range(max(one_shot, two_shot_push) + 16, 4 * 1024 * MB)
        hier_ring = (
            Range(hier_ring_from, ring.max_bytes) if hier_ring_from else Range(0, 0)
        )
        heuristic = Heuristic(
            one_shot,
            0,
            0,
            two_shot_push_threshold=two_shot_push,
            ring_simple=ring,
            hier_ring_simple=hier_ring,
        )
        return AllReduceConfig(
            graph=heuristic,
            eager=heuristic,
            num_push_blocks=min(num_sm, 64),
            num_pull_blocks=32,
            num_mc_blocks=None,
            # one ring channel per CU
            num_ring_simple_channels=num_sm,
        )

    # world size: (1shot_push up to, 2shot_push up to). TP8 stops 2shot_push at
    # 8 MB although it wins back to back to 32 MB: serving DeepSeek-V4-Flash,
    # its 16 MB prefill all-reduces halved prefill throughput, and ring_simple
    # there matches RCCL.
    cutoffs = {
        2: (64 * KB, 8 * MB),
        3: (64 * KB, 8 * MB),
        4: (64 * KB, 16 * MB),
        5: (64 * KB, 8 * MB),
        6: (64 * KB, 16 * MB),
        7: (64 * KB, 16 * MB),
        8: (64 * KB, 8 * MB),
    }
    # That stall needs kernel arguments in host memory (HIP_FORCE_DEV_KERNARG
    # unset or 0). With HIP_FORCE_DEV_KERNARG=1 the kernels after a 2shot_push
    # run at full speed, so TP2/4/8 take 2shot_push to the last size it wins
    # back to back. 1shot_push also serves decode further, to the last size it
    # wins in CUDA graphs with a late rank (768 KB at TP8, also with a GEMM
    # before it, 384 KB in partition mode; 1 MB at TP2/4: at 2 MB 2shot_push
    # wins back to back and with a late rank).
    if dev_kernarg:
        tp8_one_shot = 768 * KB if spx else 384 * KB
        cutoffs.update(
            {2: (1 * MB, 16 * MB), 4: (1 * MB, 16 * MB), 8: (tp8_one_shot, 32 * MB)}
        )
    # Where the group is made of partition pairs (both partitions of every
    # accelerator), hier_ring_simple takes over from 2shot_push and ring_simple
    # from these sizes; the table keeps them as the fallback for other groups.
    # An accelerator's partitions share its links to the others, while the
    # link between them is separate, so splitting every chunk across the pair
    # cuts what each accelerator sends to the others from 2 * (2m - 1) / 2m of
    # the tensor (m accelerators) to 2 * (m - 1) / m. Back to back (graph,
    # bf16, median of 3) it beats ring_simple by 10-17% from 64 MB to 256 MB at
    # TP4 and TP8, and 2shot_push from 12 MB at TP4 and 20 MB at TP8. With `=0`
    # it takes ring_simple's whole range at TP4 / TP6 / TP8. Every ring_simple
    # hop waits out a store drain and a counter hand-off (about 9.5 us at TP8,
    # so 134-158 us from 8 to 32 MB however large the chunks), and the hier
    # ring's 2m - 1 steps are half of ring_simple's 2 * (2m - 1): 9-32% faster
    # with a late rank, with and without CUDA graphs, from 12 to 64 MB.
    # TP4 `=1`: 2shot_push_pairs (gathering through the pairs above 8 MB) keeps
    # up to 12 MB, where hier_ring_simple lost to AITER back to back on DPX.
    hier_ring_from = (
        {4: 12 * MB + 16, 8: 16 * MB + 16}
        if dev_kernarg
        else {ws: cutoffs[ws][1] + 16 for ws in (4, 6, 8)}
    )
    configs = {
        ws: config(*cutoff, hier_ring_from.get(ws, 0)) for ws, cutoff in cutoffs.items()
    }
    # 12 and 16 ranks span two hosts in one fabric clique, a block per CU.
    # Tuned on partition pairs (6 + 6 and 8 + 8 ranks) back to back and with a
    # late rank, graph mode, alike with either HIP_FORCE_DEV_KERNARG, which
    # leaves the kernels after these all-reduces at their normal speed here
    # (an fp8 cast after each, eager, up to 48 MB).
    # TP16: across hosts 2shot_push pays two fabric hops, so 1shot_push wins to
    # 256 KB, and a block per CU keeps 2shot_push ahead of RCCL to 64 MB. When
    # both partitions of every accelerator are in the group, hier_2shot_push
    # reduces each pair first, so only half the tensor crosses the fabric:
    # above 2 MB it beats 2shot_push by 13-33% back to back and takes over to
    # 32 MB, where the default max_size caps it. Up to 2 MB 2shot_push stays:
    # it is 13% faster than hier with a late rank, as in serving after the MoE,
    # and 7-11% slower back to back at 512 KB-1 MB. 2shot_push_pairs then takes
    # 32-40 MB, 9-15% ahead of hier_ring_simple, and hier_ring_simple the
    # sizes above, 19-23% ahead of 2shot_push at 48-64 MB and 10-20% ahead of
    # ring_simple at 128-256 MB. Other groups keep 2shot_push to 64 MB and
    # ring_simple above.
    tp16 = Heuristic(
        256 * KB,
        0,
        0,
        two_shot_push_threshold=64 * MB,
        hier_2shot_push=Range(2 * MB + 16, 64 * MB),
        ring_simple=Range(64 * MB + 16, 4 * 1024 * MB),
        hier_ring_simple=Range(40 * MB + 16, 4 * 1024 * MB),
    )
    configs[16] = configs[8]._replace(graph=tp16, eager=tp16, num_push_blocks=num_sm)
    # TP12 (partition pairs over 6 accelerators): 1shot_push to 384 KB, then
    # 2shot_push_pairs to 48 MB, hier_ring_simple above. Sizes that do not split
    # into whole warp hunks per rank (powers of two) cost the unrolled kernels
    # and the rings up to 50% here, so the cutoffs keep every measured size
    # within 5% of the fastest path but 40 MB (RCCL 15% ahead). ring_simple
    # loses to RCCL at 64 MB, so other groups take RCCL above 48 MB.
    tp12 = Heuristic(
        384 * KB,
        0,
        0,
        two_shot_push_threshold=48 * MB,
        hier_ring_simple=Range(48 * MB + 16, 4 * 1024 * MB),
    )
    configs[12] = configs[8]._replace(graph=tp12, eager=tp12, num_push_blocks=num_sm)
    if spx and dev_kernarg:
        # SPX (a whole accelerator per rank), tuned at TP2/TP4: a push block
        # per CU, as many as the device reports (num_sm); 1shot_push beats
        # RCCL to 6 MB at TP2 and 2 MB at TP4; 2shot_push beats ring_simple to
        # 96 MB at TP2 and 160 MB at TP4, where ring_simple loses to RCCL at
        # 80-112 MB. 2shot push workspace is 4x its top size per rank; a 2 MB
        # ring FIFO per channel (one channel per CU) is as fast as 4 MB and
        # halves the ring's workspace.
        def spx_row(world_size: int, one_shot: int, two_shot: int) -> AllReduceConfig:
            heuristic = Heuristic(
                one_shot,
                0,
                0,
                two_shot_push_threshold=two_shot,
                ring_simple=Range(two_shot + 16, 4 * 1024 * MB),
            )
            return configs[world_size]._replace(
                graph=heuristic,
                eager=heuristic,
                num_push_blocks=num_sm,
                default_max_size=two_shot_push_slot_bytes(two_shot, world_size),
                ring_simple_buffer_size=2 * MB,
            )

        configs[2] = spx_row(2, 6 * MB, 96 * MB)
        configs[4] = spx_row(4, 2 * MB, 160 * MB)
    return configs


# SM120 (RTX PRO 6000) has no NVLink, so CustomAllReduceV2 runs here only over
# PCIe P2P (SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_PCIE), with push algorithms only.
# Measured at TP8 in CUDA graphs: 2shot_push beats NCCL's ring 3.5-5x up to
# 640 KB and ties it at 2.5 MB; 1shot_push loses to 2shot_push from 60 KB.
@cache
def _sm120_pcie_configs(num_sm: int) -> dict[int, AllReduceConfig]:
    push_only = Heuristic(0, 0, 0, two_shot_push_threshold=2 * MB)
    config = AllReduceConfig(
        graph=push_only,
        eager=push_only,
        num_push_blocks=num_sm,
        num_pull_blocks=num_sm,
        num_mc_blocks=None,
    )
    return {world_size: config for world_size in range(2, 9)}


@cache
def _get_all_reduce_configs(spx: bool = False) -> dict[int, AllReduceConfig]:
    props = torch.cuda.get_device_properties()
    num_sm = props.multi_processor_count
    if torch.version.hip:
        # ROCm reports gfx9xx as capability 9.x: never fall into the SM90 table
        if props.gcnArchName.startswith("gfx1250"):
            dev_kernarg = os.environ.get("HIP_FORCE_DEV_KERNARG") == "1"
            return _rocm_gfx1250_configs(num_sm, dev_kernarg, spx)
        return _rocm_configs(num_sm)
    cuda_major, cuda_minor = torch.cuda.get_device_capability()
    if cuda_major == 12:
        return _sm120_pcie_configs(num_sm)
    if cuda_major == 9:
        return _sm90_configs(num_sm)
    if cuda_major == 10:
        if cuda_minor >= 7:
            return _sm107_configs(num_sm)
        return _sm100_configs(num_sm)

    default = AllReduceConfig(
        graph=Heuristic(1 * MB, 1 * MB, 16 * MB),
        eager=Heuristic(1 * MB, 1 * MB, 16 * MB),
        num_push_blocks=num_sm,
        num_pull_blocks=num_sm,
        num_mc_blocks=None,
    )
    return {world_size: default for world_size in range(2, 17)}


@cache
def get_supported_world_sizes() -> tuple[int, ...]:
    return tuple(_get_all_reduce_configs())


@cache
def get_all_reduce_config(world_size: int, spx: bool = False) -> AllReduceConfig:
    """Tuned thresholds and block counts for the current arch / world size.

    SM90, SM100, SM107 and SM120 (PCIe push only) are benchmarked; other archs get a
    conservative default (1 MB one-shot crossovers, no multicast). ``spx``
    (ROCm gfx1250: every rank is a whole accelerator) picks the SPX rows.
    """
    return _get_all_reduce_configs(spx)[world_size]
