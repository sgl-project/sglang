"""Inspect schedules and edit node chains on CUDA graph templates."""

from __future__ import annotations

import hashlib
from graphlib import TopologicalSorter
from typing import Callable, Optional, Sequence

from sglang.srt.live_update.cuda_graph import driver


def add_copy_after(graph, node, params):
    """Insert a kernel after ``node`` and transfer its attributes and outgoing edges."""
    outs = [(f, t, d) for f, t, d in driver.edges(graph) if int(f) == int(node)]
    for f, t, d in outs:
        driver.remove_edge(graph, f, t, d)
    copy = driver.add_kernel_node(graph, [node], params)
    driver.copy_node_attributes(copy, node)
    for _, t, d in outs:
        driver.add_edge(graph, copy, t, d)
    return copy


def serialize_inputs(graph, targets: set[int]) -> int:
    """Rewrite all PDL inputs in one edge pass. Count affected nodes, not edges."""
    if not targets:
        return 0
    changed = set()
    for f, t, d in driver.edges(graph):
        if int(t) in targets and driver.is_programmatic(d):
            driver.remove_edge(graph, f, t, d)
            driver.add_edge(graph, f, t)
            changed.add(int(t))
    return len(changed)


def ordered_schedule(graph, subset) -> tuple:
    """Return a unique kernel order, the consecutive edges and any extra waits.

    An extra edge is NOT assumed redundant (particularly with PDL). Only a
    separately verified new capture can authorize its removal on a clone.
    """
    by_id = {int(n): n for n in subset}
    if not by_id or any(not driver.is_kernel_node(n) for n in by_id.values()):
        raise ValueError("schedule requires a nonempty kernel region")
    incoming = dict.fromkeys(by_id, 0)
    outgoing = {i: [] for i in by_id}
    ext_in, ext_out = set(), set()
    internal = {}
    for f, t, d in driver.edges(graph):
        a, b = int(f), int(t)
        if a in by_id and b in by_id:
            if (a, b) in internal:
                raise ValueError("parallel schedule edges")
            if driver.is_programmatic(d):
                driver.pdl_signature(d)
            elif d.from_port or d.to_port:
                raise ValueError("unsupported schedule ports")
            internal[a, b] = (f, t, d)
            incoming[b] += 1
            outgoing[a].append(b)
        elif a in by_id:
            ext_out.add(a)
        elif b in by_id:
            ext_in.add(b)
    ready = [i for i, degree in incoming.items() if not degree]
    order = []
    while len(ready) == 1:
        current = ready.pop()
        order.append(current)
        for nxt in outgoing[current]:
            incoming[nxt] -= 1
            if not incoming[nxt]:
                ready.append(nxt)
    if len(order) != len(by_id):
        raise ValueError("schedule has no unique kernel order")
    if ext_in - {order[0]} or ext_out - {order[-1]}:
        raise ValueError("external edge at schedule interior")
    chain = [internal.pop(pair) for pair in zip(order, order[1:])]
    return tuple(by_id[i] for i in order), chain, list(internal.values())


def _chain_owners(chains: Sequence) -> dict[int, int]:
    owners = {}
    for i, chain in enumerate(chains):
        for node in chain:
            key = int(node)
            if key in owners:
                raise ValueError("overlapping node chains")
            owners[key] = i
    return owners


def chain_edges(graph, chains: Sequence) -> list:
    """Partition a single edge snapshot for disjoint chains on an immutable graph.

    Include an inter-chain edge at both endpoints. Singletons do not need an
    edge list for ordered_subgraph_nodes.
    """
    if not any(len(c) > 1 for c in chains):
        return [()] * len(chains)
    owners = _chain_owners(chains)
    groups = [[] for _ in chains]
    for edge in driver.edges(graph):
        src, dst = owners.get(int(edge[0])), owners.get(int(edge[1]))
        if src is not None:
            groups[src].append(edge)
        if dst is not None and dst != src:
            groups[dst].append(edge)
    return groups


_PREFIX = frozenset(("event_wait", "semaphore_wait", "host", "batch_mem_op", "h2d"))
_SUFFIX = frozenset(("event_record", "semaphore_signal", "host", "batch_mem_op", "d2h"))
BOUNDARY_KINDS = _PREFIX | _SUFFIX


def ordered_subgraph_nodes(
    graph,
    subset,
    *,
    incident=None,
    region=False,
    preserve_boundaries=False,
    preserve_host_callbacks=False,
    preserve_batch_mem_ops=False,
    preserved_copies=None,
    internal_barriers: frozenset[int] = frozenset(),
) -> list:
    """Order a single-entry, single-exit linear chain.

    Only original, recorded regions may leave waits, signals and declared
    side effects outside the edit. Validate the full chain first: never
    move an interior side effect or side edge across a computation.
    """
    subset = list(subset)
    if not subset:
        return []
    by_id = {}
    boundaries = {}
    for n in subset:
        kind = driver.node_kind(n)
        if kind == "memcpy" and preserved_copies:
            kind = preserved_copies.get(int(n), kind)
        if region and preserve_boundaries and kind in BOUNDARY_KINDS:
            if kind == "host" and not preserve_host_callbacks:
                raise ValueError("host callback requires preserve_host_callbacks=True")
            if kind == "batch_mem_op" and not preserve_batch_mem_ops:
                raise ValueError(
                    "batch memory operation requires preserve_batch_mem_ops=True"
                )
            boundaries[int(n)] = kind
        elif kind not in ("kernel", "memset", "empty") and not (
            region and kind == "memcpy"
        ):
            raise ValueError(f"unsupported node in recorded chain: {kind}")
        by_id[int(n)] = n
    if len(boundaries) == len(by_id):
        raise ValueError("boundary-only region has no replaceable body")
    if len(subset) == 1:
        return [subset[0]]
    nxt: dict[int, int] = {}
    has_in: set[int] = set()
    ext_in: set[int] = set()
    ext_out: set[int] = set()
    for f, t, _ in driver.edges(graph) if incident is None else incident:
        fi, ti = int(f), int(t)
        f_in, t_in = fi in by_id, ti in by_id
        if f_in and t_in:
            if fi in nxt or ti in has_in:
                raise ValueError("op subgraph is not a single linear chain")
            nxt[fi] = ti
            has_in.add(ti)
        elif t_in:
            ext_in.add(ti)
        elif f_in:
            ext_out.add(fi)
    roots = [nid for nid in by_id if nid not in has_in]
    if len(roots) != 1:
        raise ValueError("op subgraph has no unique entry node")
    ordered_ids = []
    cur: Optional[int] = roots[0]
    while cur is not None:
        ordered_ids.append(cur)
        cur = nxt.get(cur)
    if len(ordered_ids) != len(by_id):
        raise ValueError("op subgraph is disconnected")
    entry_id, exit_id = ordered_ids[0], ordered_ids[-1]
    if ext_in - {entry_id} or ext_out - {exit_id}:
        raise ValueError("external edges connect to an interior node of the op chain")
    if boundaries:
        start, end = 0, len(ordered_ids)
        while boundaries.get(ordered_ids[start]) in _PREFIX:
            start += 1
        while boundaries.get(ordered_ids[end - 1]) in _SUFFIX:
            end -= 1
        ordered_ids = ordered_ids[start:end]
        if any(n in boundaries and n not in internal_barriers for n in ordered_ids):
            raise ValueError(
                "expected leading waits or H2D, trailing signals or D2H, "
                "or explicitly preserved boundary operations; mark interior barriers"
            )
    return [by_id[nid] for nid in ordered_ids]


def region_segments(
    graph,
    nodes,
    barriers,
    *,
    preserve_host_callbacks=False,
    preserve_batch_mem_ops=False,
    preserved_copies=None,
):
    """Partition one finished chain at explicit, nonempty groups of side effects.

    Validate the full chain before separating it. Checking the bodies in
    isolation would miss a branch into a barrier or a bypass around it.
    """
    marked = frozenset().union(*barriers)
    ordered = ordered_subgraph_nodes(
        graph,
        nodes,
        region=True,
        preserve_boundaries=True,
        preserve_host_callbacks=preserve_host_callbacks,
        preserve_batch_mem_ops=preserve_batch_mem_ops,
        preserved_copies=preserved_copies,
        internal_barriers=marked,
    )
    positions = {int(n): i for i, n in enumerate(ordered)}
    parts = []
    start = 0
    for group in barriers:
        if not group or not group <= positions.keys():
            raise ValueError("expected a nonempty interior region barrier")
        first = min(positions[n] for n in group)
        end = first + len(group)
        gap = ordered[first:end]
        if first <= start or {int(n) for n in gap} != group:
            raise ValueError("expected disjoint ordered barriers between computations")
        if any(
            driver.node_kind(n) not in BOUNDARY_KINDS
            and not (preserved_copies and int(n) in preserved_copies)
            for n in gap
        ):
            raise ValueError(
                "region barrier may only contain synchronization, callbacks or declared host transfers"
            )
        parts.append(tuple(ordered[start:first]))
        start = end
    if start >= len(ordered):
        raise ValueError("missing computation after region barrier")
    parts.append(tuple(ordered[start:]))
    return parts


MAX_CHILD_DEPTH = 8


def child_fingerprint(
    node,
    describe: Callable[[driver.KernelNode], tuple],
    *,
    describe_memory: Optional[Callable] = None,
    depth: int = 1,
) -> str:
    """Bind a whole child DAG without depending on driver handles or enumeration order."""
    if depth > MAX_CHILD_DEPTH:
        raise ValueError("child graph nesting limit exceeded")
    child = driver.child_graph(node)
    nodes = {int(n): n for n in driver.nodes(child)}
    if not nodes:
        raise ValueError("expected a nonempty child graph")
    parents = {key: set() for key in nodes}
    sinks = set(nodes)
    for src, dst, data in driver.edges(child):
        if driver.is_programmatic(data) or data.from_port or data.to_port:
            raise ValueError("child graph requires ordinary dependencies")
        a, b = int(src), int(dst)
        if a not in nodes or b not in nodes or a in parents[b]:
            raise ValueError("invalid or duplicate child graph edge")
        parents[b].add(a)
        sinks.discard(a)
    if len(sinks) != 1 or sum(not p for p in parents.values()) != 1:
        raise ValueError("child graph needs a single entry and exit")

    # The single sink covers every ancestor. Reject indistinguishable siblings:
    # their hashes alone would lose which branch is shared by two successors.
    hashes = {}
    seen = set()
    has_compute = False
    for key in TopologicalSorter(parents).static_order():
        n = nodes[key]
        kind = driver.node_kind(n)
        if kind == "kernel":
            value = describe(driver.kernel_node_at(n))
        elif kind == "child":
            value = child_fingerprint(
                n, describe, describe_memory=describe_memory, depth=depth + 1
            )
        elif kind in ("memcpy", "memset") and describe_memory is not None:
            value = describe_memory(kind, n)
        elif kind == "empty":
            value = None
        else:
            raise ValueError(f"unsupported child graph node: {kind}")
        has_compute |= kind in ("kernel", "child")
        deps = sorted(hashes[p] for p in parents[key])
        digest = hashlib.sha256(repr((kind, value, deps)).encode()).hexdigest()
        if digest in seen:
            raise ValueError("ambiguous parallel child graph nodes")
        seen.add(digest)
        hashes[key] = digest
    if not has_compute:
        raise ValueError("child graph contains no computation")
    return hashes[sinks.pop()]


def splice_chain(
    graph,
    old_nodes: Sequence,
    new_specs: Sequence,
    *,
    pdl_safe: bool = True,
    serialize_outputs: bool = False,
) -> list:
    """Replace a single-entry, single-exit linear chain ``old_nodes`` in ``graph`` with ``new_specs`` (N -> M).

    Each item in ``new_specs`` must expose ``.kind``, ``.params``, and (for
    kernels) ``.src_node``. Returns the newly created ``CUgraphNode`` handles in launch order.
    """
    return splice_chains(
        graph,
        [(old_nodes, new_specs)],
        pdl_safe=pdl_safe,
        serialize_outputs=serialize_outputs,
    )[0]


def splice_chains(
    graph, replacements: Sequence, *, pdl_safe: bool, serialize_outputs: bool
) -> list[list]:
    """Splice disjoint, already ordered chains on a private graph in one edge pass.

    Resolve both ends before deleting any nodes: adjacent replacements share
    a boundary edge and CUDA may recycle a deleted node's handle immediately.
    """
    if not replacements:
        return []
    if any(not old or not new for old, new in replacements):
        raise ValueError("cannot splice an empty chain")
    owners = _chain_owners([old for old, _ in replacements])
    boundary = []
    for f, t, d in driver.edges(graph):
        fi, ti = int(f), int(t)
        src, dst = owners.get(fi), owners.get(ti)
        if src == dst:  # internal to one chain, or unrelated to all of them
            continue
        if dst is not None and ti != int(replacements[dst][0][0]):
            raise ValueError(
                "cannot splice chain with external edge into interior node"
            )
        if src is not None and fi != int(replacements[src][0][-1]):
            raise ValueError(
                "cannot splice chain with external edge out of interior node"
            )
        if d is not None and driver.is_programmatic(d):
            if (
                dst is not None
                and (not pdl_safe or replacements[dst][1][0].kind != "kernel")
            ) or (
                src is not None
                and (serialize_outputs or replacements[src][1][-1].kind != "kernel")
            ):
                d = None
        boundary.append((src, dst, f, t, d))
    for old, _ in replacements:
        for n in old:
            driver.destroy_node(n)
    chains = [_add_chain(graph, specs) for _, specs in replacements]
    for src, dst, f, t, data in boundary:
        pred = f if src is None else chains[src][-1]
        succ = t if dst is None else chains[dst][0]
        driver.add_edge(graph, pred, succ, data)
    return chains


def _add_chain(graph, new_specs: Sequence) -> list:
    created: list = []
    for i, spec in enumerate(new_specs):
        pdl = getattr(spec, "incoming_pdl", None)
        if pdl is not None:
            if not i or spec.kind != "kernel" or new_specs[i - 1].kind != "kernel":
                raise ValueError("PDL requires two adjacent kernels inside the chain")
            driver.pdl_signature(pdl)
        deps = [created[-1]] if created else []
        if spec.kind == "kernel":
            n = driver.add_kernel_node(graph, deps if pdl is None else [], spec.params)
            if spec.src_node is not None:
                driver.copy_node_attributes(n, spec.src_node)
            if pdl is not None:
                driver.add_edge(graph, created[-1], n, pdl)
        elif spec.kind == "memset":
            n = driver.add_memset_node(graph, deps, spec.params)
        elif spec.kind == "memcpy":
            n = driver.add_memcpy_node(graph, deps, spec.params)
        elif spec.kind == "empty":
            n = driver.add_empty_node(graph, deps)
        else:
            raise ValueError(f"unsupported spliced node kind: {spec.kind}")
        created.append(n)
    return created
