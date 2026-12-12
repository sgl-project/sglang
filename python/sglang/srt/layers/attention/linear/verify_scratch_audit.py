"""Debug audit of the verify writers on request-unit verify scratch.

Runs under ``SGLANG_DEBUG_POISON_POOL`` only, during the eager warmup of each
captured target-verify graph with at least two requests. After a priming run,
the warmup step runs twice, the requests mapped to two disjoint sets of request
units (the second reversed), each run from the same committed state, and the
audit checks that

- each request's verify scratch comes out bitwise the same at its unit in both
  runs, and differs from what the unit held before (a permuting, missing or
  wrong-step writer fails this);
- the guard units on either side of the audited units do not change (a writer
  that strays past its units fails this).

It covers only what warmup runs; the per-kernel strided tests are the primary
guard. Pools whose verify runs through the ReplaySSM ring, and fused accept,
are skipped: their scratch is read across rounds, not rewritten per step. So
are backends whose in-graph metadata prep refills their own request units and
state slots (``audits_verify_scratch_maps``), which would discard the audit's
maps. The audit touches only the arena bytes backed at warmup: with the arena
backed after capture, only the sink is, and the audit does not run.
"""

from __future__ import annotations

import logging
from typing import Callable, List

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.verify_scratch_writers import (
    linear_attn_backends,
)
from sglang.srt.mem_cache.kv.memory.arena import poison

logger = logging.getLogger(__name__)


def _scratch_parts(state_pool) -> List[torch.Tensor]:
    """The per-step verify scratch, each ``[L, units, steps, ...]``, without
    the parts that hold no element (a kernel-1 conv window), which no writer
    can write."""
    cache = state_pool.mamba_cache
    parts = list(cache.intermediate_conv_window)
    if cache.intermediate_ssm is not None:
        parts.append(cache.intermediate_ssm)
    return [p for p in parts if p.numel()]


def _entries(part: torch.Tensor) -> torch.Tensor:
    """The arena entries ``part`` (``[L, entry, ...]``) lives in, as
    ``[entries, entry_bytes]`` bytes from the arena's first byte, where every
    band's entry ``i`` starts at ``i`` entry sizes."""
    entry_bytes = part.stride(1) * part.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=part.device).set_(
        part.untyped_storage()
    )
    count = raw.numel() // entry_bytes
    return raw.as_strided((count, entry_bytes), (entry_bytes, 1), 0)


def _sums(t: torch.Tensor, by: int) -> torch.Tensor:
    """Per-index checksums of ``t``'s bytes along dim ``by``: equal bytes give
    equal sums, and a write almost surely changes them."""
    t = t.movedim(by, 0).contiguous()
    return t.view(torch.uint8).view(t.shape[0], -1).to(torch.int64).sum(dim=1)


def _written(t: torch.Tensor) -> torch.Tensor:
    """Per index of dim 1: whether any of its words differs from the poison."""
    t = t.movedim(1, 0).contiguous()
    return (t.view(torch.int16).view(t.shape[0], -1) != 0x7FC1).any(dim=1)


def audit_request_scratch(
    backends,
    state_pool,
    bs: int,
    run_once: Callable[[], object],
    sink_bytes: int,
    backed_bytes: int,
) -> None:
    """Run ``run_once`` over two disjoint unit maps of ``bs`` requests and check
    the verify scratch writes (see the module docstring).

    ``backends`` are the linear backends whose static per-bs request units,
    verify scratch rows and state slots the step reads. A captured batch's
    requests all share the sink slot, whose committed conv window verify rolls
    in place; the audit gives them their own zeroed slots instead, so each run
    is deterministic. The audited units sit mid-band between two guard runs of
    ``bs`` units each; a write past either map lands in a guard. The audited
    units and slots, unowned during warmup, are poisoned again afterwards. All
    of them lie in the arena's first ``backed_bytes``, past its first
    ``sink_bytes``."""
    parts = _scratch_parts(state_pool)
    cache = state_pool.mamba_cache
    committed = [t for t in (cache.temporal, *cache.conv) if t.numel()]
    if not parts or not committed:
        return
    entries = _entries(parts[0])
    slot_entries = _entries(committed[0])
    unit_bytes = entries.shape[1]
    slot_bytes = slot_entries.shape[1]
    # Only the backed prefix may be touched; the slots sit below the units.
    units = min(entries.shape[0], backed_bytes // unit_bytes)
    lo = max(-(-sink_bytes // unit_bytes), units // 2 - 2 * bs)
    first_slot = -(-sink_bytes // slot_bytes)
    if (
        lo + 4 * bs > units
        or first_slot + bs > min(t.shape[1] for t in committed)
        or (first_slot + bs) * slot_bytes > lo * unit_bytes
    ):
        return  # too small to place the audit apart from the sink, in backed bytes
    device = entries.device
    maps = (
        torch.arange(lo + bs, lo + 2 * bs, dtype=torch.int32, device=device),
        torch.arange(
            lo + 3 * bs - 1, lo + 2 * bs - 1, -1, dtype=torch.int32, device=device
        ),
    )
    guards = torch.cat(
        [torch.arange(lo, lo + bs), torch.arange(lo + 3 * bs, lo + 4 * bs)]
    ).to(device)
    slots = slice(first_slot, first_slot + bs)
    graph_rows = [
        (
            b.request_units_list[bs - 1],
            b.verify_scratch_rows_list[bs - 1],
            b.forward_metadata.mamba_cache_indices[:bs],
        )
        for b in backends
    ]
    saved_rows = [tuple(t.clone() for t in rows) for rows in graph_rows]

    def run(unit_map):
        for units_, scratch_rows, state_slots in graph_rows:
            units_.copy_(unit_map)
            scratch_rows.copy_(unit_map)
            state_slots.copy_(torch.arange(slots.start, slots.stop, device=device))
        for t in committed:
            t[:, slots].zero_()
        guard_sums = _sums(entries[guards], 0)
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        at_units = [p[:, unit_map.long()] for p in parts]
        return (
            [_sums(p, 1) for p in at_units],
            [_written(p) for p in at_units],
            _sums(entries[guards], 0) != guard_sums,
        )

    try:
        poison(entries[lo : lo + 4 * bs])
        runs = [run(unit_map) for unit_map in maps]
    finally:
        for rows, saved in zip(graph_rows, saved_rows):
            for t, kept in zip(rows, saved):
                t.copy_(kept)
        poison(entries[lo : lo + 4 * bs])
        poison(slot_entries[slots])

    problems = []
    for name, (_, _, guard_changed) in zip(("first", "second"), runs):
        if bool(guard_changed.any()):
            problems.append(
                f"the {name} map's run wrote guard units "
                f"{guards[guard_changed].tolist()} next to its units"
            )
    (first_sums, first_written, _), (second_sums, second_written, _) = runs
    for i, part in enumerate(parts):
        shape = tuple(part.shape)
        unwritten = ~(first_written[i] & second_written[i])
        if bool(unwritten.any()):
            problems.append(
                f"scratch part {i} {shape} was not written for requests "
                f"{unwritten.nonzero().flatten().tolist()}"
            )
        differs = first_sums[i] != second_sums[i]
        if bool(differs.any()):
            problems.append(
                f"scratch part {i} {shape} differs between the two unit maps "
                f"for requests {differs.nonzero().flatten().tolist()}"
            )
    if problems:
        raise RuntimeError(
            f"verify scratch audit failed at bs={bs}: " + "; ".join(problems)
        )
    logger.info("Verify scratch audit passed at bs=%d", bs)


def audit_verify_scratch_writers(attn_backend, bs: int, run_once) -> None:
    """The audit for a captured target-verify graph of ``bs`` requests; a no-op
    unless ``SGLANG_DEBUG_POISON_POOL`` is set and a linear backend keeps
    request-unit verify scratch."""
    if not envs.SGLANG_DEBUG_POISON_POOL.get() or bs < 2:
        return
    by_pool = {}
    for backend in linear_attn_backends(attn_backend):
        pool = backend.state_pool
        if (
            pool is None
            or not pool.verify_scratch_by_request_unit
            or pool.enable_linear_replayssm_spec
            or backend.accept_count is not None
            or not backend.request_units_list
            or not backend.verify_scratch_rows_list
            or not type(backend).audits_verify_scratch_maps
        ):
            continue
        by_pool.setdefault(id(pool), (pool, []))[1].append(backend)
    for pool, backends in by_pool.values():
        arena = pool._arena
        audit_request_scratch(
            backends, pool, bs, run_once, arena.sink_bytes, arena.accessible_bytes
        )
