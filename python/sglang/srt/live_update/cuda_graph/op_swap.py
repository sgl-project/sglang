"""Replace recorded sites on a private clone; the original graph pool stays live."""

from sglang.srt.live_update.cuda_graph import topology
from sglang.srt.live_update.cuda_graph.capture import capture_op_params
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


def edit(template, sites, swaps, op_impls):
    count = 0
    for change in swaps:
        targets = [s for s in sites if s.op == change.op]
        if not targets:
            continue
        if change.op not in op_impls:
            raise GraphUpdateRefused(f"no launcher for {change.op}")
        graphs, chains = capture_op_params(
            op_impls[change.op], targets, communication=change.communication
        )
        for site, chain in zip(targets, chains, strict=True):
            site.nodes = tuple(topology.splice_chain(template, site.nodes, chain))
            count += len(chain)
        del graphs  # the splice has copied both argument bytes and launch attributes
    return count
