"""Isolated, linear operator chains. Always serialize new boundary dependencies."""

from typing import Optional, Sequence

from sglang.srt.live_update.cuda_graph import driver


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
    owners = _chain_owners(chains)
    if not any(len(c) > 1 for c in chains):
        return [()] * len(chains)
    groups = [[] for _ in chains]
    for edge in driver.edges(graph):
        src, dst = owners.get(int(edge[0])), owners.get(int(edge[1]))
        if src is not None:
            groups[src].append(edge)
        if dst is not None and dst != src:
            groups[dst].append(edge)
    return groups


def ordered_subgraph_nodes(graph, subset, *, incident=None):
    if not subset or any(
        driver.node_kind(n) not in ("kernel", "memset", "empty") for n in subset
    ):
        raise ValueError("expected a nonempty kernel/memset/empty chain")
    by_id = {int(n): n for n in subset}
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

    return [by_id[i] for i in ordered_ids]


def splice_chain(graph, old_nodes, new_specs):
    """Splice one validated chain on a private clone. Use full dependencies even for PDL."""
    if not new_specs or list(
        map(int, ordered_subgraph_nodes(graph, old_nodes))
    ) != list(map(int, old_nodes)):
        raise ValueError("invalid chain replacement")
    ids = {int(n) for n in old_nodes}
    inputs, outputs = [], []
    for f, t, _ in driver.edges(graph):
        if int(t) in ids and int(f) not in ids:
            inputs.append(f)
        if int(f) in ids and int(t) not in ids:
            outputs.append(t)
    for n in old_nodes:
        driver.destroy_node(n)
    chain = []
    for spec in new_specs:
        if spec.kind == "kernel":
            n = driver.add_kernel_node(graph, inputs, spec.params)
            driver.copy_node_attributes(n, spec.src_node)
        elif spec.kind == "memset":
            n = driver.add_memset_node(graph, inputs, spec.params)
        elif spec.kind == "empty":
            n = driver.add_empty_node(graph, inputs)
        else:
            raise ValueError(f"unsupported replacement: {spec.kind}")
        chain.append(n)
        inputs = [n]
    for target in outputs:
        driver.add_edge(graph, chain[-1], target)
    return chain
