# SPDX-License-Identifier: Apache-2.0
"""The corrector head's candidate pool in one launch (pool_head.cuh): the rank select, the exchange of the
ranks' candidates and the pool select of ``pool_select.py``'s two ClusterSelect launches and the multimem
all-gather between them, bitwise, as one PDL launch of one 8-CTA cluster per request.

The exchange is a symmetric multicast buffer of uint32 words, [2 parities, max_bs, world, (S + 2) K / 2],
written by multicast stores and read by polling (Lamport: a word reads empty until written; a reader
empties what it read). Collective at construction (the rendezvous)."""

from functools import cache
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}

CTAS = 8  # one cluster per request
MAX_SLOTS = 15
MAX_THREADS = 512
PROF_SLOTS = 32
# A peer that has not published within this faults the rank (below SGLang's watchdog).
PEER_DEADLINE_NS = 60_000_000_000


@cache
def _load():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_pool_head",
        cuda_files=[_cuh_file()],
        cuda_wrappers=[("run", "k31_pool_head::Binding::run")],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


def refusals(*, world, slots, k, pool, shard, num_org) -> list:
    """Why the one-launch pool cannot serve this head (empty: it can)."""
    reasons = []
    if not 1 <= slots <= MAX_SLOTS:
        reasons.append(f"{slots} draft slots (1..{MAX_SLOTS})")
    if k % (8 * CTAS) or k // CTAS > 512:
        reasons.append(f"{k} candidates per rank (a multiple of 64, at most 4096)")
    if (world * k) % (8 * CTAS):
        reasons.append(f"{world} x {k} gathered candidates")
    if shard % (8 * CTAS):
        reasons.append(f"a shard of {shard} columns (a multiple of 64)")
    if num_org < k:
        reasons.append(f"a shard of {num_org} valid columns below {k}")
    if not 1 <= pool <= world * k:
        reasons.append(f"a pool of {pool} from {world} x {k}")
    threads = max(256, (max(shard, world * k) // (8 * CTAS) + 31) // 32 * 32)
    if threads > MAX_THREADS:
        reasons.append(f"{threads} threads per CTA (at most {MAX_THREADS})")
    return reasons


class PoolHead:
    """``run(logits_rows, block, base, cand)``: the pool of ``bs = rows / block`` requests from the
    block rows' shard logits (slot s of request b is row b * block + 1 + s) into ``base[:bs]`` [S, pool]
    BF16 and ``cand[:bs]`` [pool] int64, the same on every rank of ``group``."""

    def __init__(
        self,
        *,
        group,
        rank,
        world,
        slots,
        k,
        pool,
        max_bs,
        num_org,
        vocab_start,
        device,
        deadline_ns=PEER_DEADLINE_NS,
        profile=False,
    ):
        """``profile``: record globaltimer at the phase ends of request 0's first CTA into ``prof``
        (tests only)."""
        self.rank, self.world, self.slots = int(rank), int(world), int(slots)
        self.k, self.pool, self.max_bs = int(k), int(pool), int(max_bs)
        self.num_org, self.vocab_start = int(num_org), int(vocab_start)
        self.deadline_ns = int(deadline_ns)
        self.row_words = (self.slots + 2) * self.k // 2
        words = 2 * self.max_bs * self.world * self.row_words
        self.buffer = symm_mem.empty((words,), dtype=torch.int32, device=device)
        handle = symm_mem.rendezvous(self.buffer, group)
        self.mc = int(handle.multicast_ptr or 0)
        self.buffer.fill_(-1)  # every word empty
        self.epoch = torch.zeros((self.max_bs,), dtype=torch.int32, device=device)
        self.prof = torch.zeros((PROF_SLOTS if profile else 0,), dtype=torch.int64, device=device)
        self.module = _load()
        if not self.mc:
            raise RuntimeError("the one-launch candidate pool needs multicast memory")
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def run(self, logits_rows, block, base, cand):
        self.module.run(
            logits_rows,
            int(block),
            self.buffer,
            self.mc,
            self.epoch,
            base,
            cand,
            self.num_org,
            self.vocab_start,
            self.k,
            self.pool,
            self.world,
            self.rank,
            self.max_bs,
            self.deadline_ns,
            self.prof,
        )


def _cuh_file() -> str:
    """pool_head.cuh, written from its vendored string constant (``pool_head_cuh``) for load_jit."""
    from . import pool_head_cuh
    from ..dsa._cuh import materialize

    return materialize(pool_head_cuh)
