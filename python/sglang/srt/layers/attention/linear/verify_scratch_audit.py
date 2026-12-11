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
are skipped: their scratch is read across rounds, not rewritten per step.
"""

from __future__ import annotations

from typing import Callable, List

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.verify_scratch_writers import (
    linear_attn_backends,
)


def _scratch_parts(state_pool) -> List[torch.Tensor]:
    """The per-step verify scratch, each ``[L, units, steps, ...]``."""
    cache = state_pool.mamba_cache
    parts = list(cache.intermediate_conv_window)
    if cache.intermediate_ssm is not None:
        parts.append(cache.intermediate_ssm)
    return parts


def _entries(part: torch.Tensor) -> torch.Tensor:
    """The request entries ``part`` lives in, as ``[units, entry_bytes]`` bytes
    from the storage's first byte."""
    entry_bytes = part.stride(1) * part.element_size()
    raw = torch.empty(0, dtype=torch.uint8, device=part.device).set_(
        part.untyped_storage()
    )
    units = part.shape[1]
    return raw.as_strided((units, entry_bytes), (entry_bytes, 1), 0)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _per_request(t: torch.Tensor, bs: int) -> torch.Tensor:
    """``[L, bs, ...]`` bytes as ``[L, bs, n]``."""
    return t.reshape(t.shape[0], bs, -1)


def audit_request_scratch(
    backends, state_pool, bs: int, run_once: Callable[[], object], sink_bytes: int
) -> None:
    """Run ``run_once`` over two disjoint unit maps of ``bs`` requests and check
    the verify scratch writes (see the module docstring).

    ``backends`` are the linear backends whose static per-bs request units and
    verify scratch rows the step reads. The audited units sit mid-band between
    two guard runs of ``bs`` units each; a write past either map lands in a
    guard. Every byte the audit touches is restored afterwards."""
    parts = _scratch_parts(state_pool)
    entries = _entries(parts[0])
    units = entries.shape[0]
    first = -(-sink_bytes // entries.shape[1])
    lo = max(first, units // 2 - 2 * bs)
    if lo + 4 * bs > units:
        return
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
    block = slice(lo, lo + 4 * bs)
    graph_rows = [
        (b.request_units_list[bs - 1], b.verify_scratch_rows_list[bs - 1])
        for b in backends
    ]
    saved_rows = [(u.clone(), s.clone()) for u, s in graph_rows]
    saved_block = entries[block].clone()
    cache = state_pool.mamba_cache
    committed = [cache.temporal, *cache.conv]

    def run(unit_map):
        for u, s in graph_rows:
            u.copy_(unit_map)
            s.copy_(unit_map)
        run_once()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        # Prime: in-graph metadata prep fills the forward's slots during the
        # step. Verify then rolls the committed conv window at those slots in
        # place (the commit restores it), so both audited runs start from the
        # committed state the priming run left.
        run(maps[0])
        slots = (
            torch.cat([b.forward_metadata.mamba_cache_indices[:bs] for b in backends])
            .clamp(min=0)
            .unique()
            .long()
        )
        saved_committed = [t[:, slots].clone() for t in committed]
        entries[block].copy_(saved_block)
        written = []
        for unit_map in maps:
            for t, kept in zip(committed, saved_committed):
                t.index_copy_(1, slots, kept)
            before = [_bytes(p[:, unit_map.long()]) for p in parts]
            guards_before = entries[guards].clone()
            run(unit_map)
            after = [_bytes(p[:, unit_map.long()]) for p in parts]
            written.append((before, after, entries[guards] != guards_before))
        for t, kept in zip(committed, saved_committed):
            t.index_copy_(1, slots, kept)
    finally:
        for (u, s), (u0, s0) in zip(graph_rows, saved_rows):
            u.copy_(u0)
            s.copy_(s0)
        entries[block].copy_(saved_block)

    problems = []
    for name, (_, _, guard_changed) in zip(("first", "second"), written):
        hit = guard_changed.any(dim=1)
        if bool(hit.any()):
            problems.append(
                f"the {name} map's run wrote guard units "
                f"{guards[hit].tolist()} next to its units"
            )
    (before, first_out, _), (_, second_out, _) = written
    for i, part in enumerate(parts):
        shape = tuple(part.shape)
        a, b, old = (_per_request(x[i], bs) for x in (first_out, second_out, before))
        unwritten = ~(a != old).any(dim=2).any(dim=0)
        if bool(unwritten.any()):
            problems.append(
                f"scratch part {i} {shape} was not written for requests "
                f"{unwritten.nonzero().flatten().tolist()}"
            )
        differs = (a != b).any(dim=2)
        if bool(differs.any()):
            values = part[:, maps[0].long()]
            problems.append(
                f"scratch part {i} {shape} differs between the two unit maps "
                f"at layers {differs.any(dim=1).nonzero().flatten().tolist()}, "
                f"requests {differs.any(dim=0).nonzero().flatten().tolist()} "
                f"(NaN fraction {float(values.float().isnan().float().mean()):.3f})"
            )
    if problems:
        raise RuntimeError(
            f"verify scratch audit failed at bs={bs}: " + "; ".join(problems)
        )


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
        ):
            continue
        by_pool.setdefault(id(pool), (pool, []))[1].append(backend)
    for pool, backends in by_pool.values():
        audit_request_scratch(backends, pool, bs, run_once, pool._arena.sink_bytes)
