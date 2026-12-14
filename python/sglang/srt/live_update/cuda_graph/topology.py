"""Inspect schedules and edit node chains on CUDA graph templates."""

from __future__ import annotations

from typing import Optional, Sequence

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


def serialize_inputs(graph, node) -> int:
    """Turn the programmatic in-edges of ``node`` into full dependencies; returns how many changed."""
    n = 0
    for f, t, d in driver.edges(graph):
        if int(t) == int(node) and driver.is_programmatic(d):
            driver.remove_edge(graph, f, t, d)
            driver.add_edge(graph, f, t)
            n += 1
    return n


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


def ordered_subgraph_nodes(graph, subset, *, incident=None) -> list:
    """Order ``subset`` of nodes in ``graph`` as a single-entry, single-exit linear chain of kernel/memset nodes.

    Raises ``ValueError`` if any node is neither kernel nor memset, if internal edges are not a single chain,
    or if any external edge enters/exits an interior node of the chain.
    """
    subset = list(subset)
    if not subset:
        return []
    by_id = {}
    for n in subset:
        if driver.node_kind(n) not in ("kernel", "memset"):
            raise ValueError("op recorded a node that is neither kernel nor memset")
        by_id[int(n)] = n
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
    return [by_id[nid] for nid in ordered_ids]


def splice_chain(
    graph,
    old_nodes: Sequence,
    new_specs: Sequence,
    *,
    pdl_safe: bool = True,
    serialize_outputs: bool = False,
) -> list:
    """Replace a single-entry, single-exit linear chain ``old_nodes`` in ``graph`` with ``new_specs`` (N -> M).

    Each item in ``new_specs`` must expose ``.kind`` (``"kernel"`` or ``"memset"``), ``.params``, and (for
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
        else:
            raise ValueError(f"unsupported spliced node kind: {spec.kind}")
        created.append(n)
    return created


def linear_kernel_nodes(graph) -> list[driver.KernelNode]:
    """Return all nodes of a single-stream throwaway capture in exact launch order.

    Raises ``ValueError`` if the graph contains non-kernel nodes (e.g. memset/memcpy) or branches.
    """
    ordered = ordered_subgraph_nodes(graph, driver.nodes(graph))
    if any(driver.node_kind(n) != "kernel" for n in ordered):
        raise ValueError("re-launched op recorded a non-kernel node")
    return [driver.kernel_node_at(n) for n in ordered]
