"""Change only the function of a verified same-ABI kernel on a private clone."""

from sglang.srt.live_update.cuda_graph import arguments, driver, topology
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


def edit(template, sites, swaps, op_impls):
    by_func = {s.old.func: s for s in swaps}
    serialize = set()
    count = 0
    for k in driver.kernel_nodes(template):
        change = by_func.get(k.func)
        if change is None:
            continue
        if (
            k.name != change.old.name
            or driver.func_name(change.new.func) != change.new.name
        ):
            raise GraphUpdateRefused("kernel identity changed")
        reasons = arguments.swap_incompatibilities(
            k.func, change.new.func, smem=k.launch.smem, block=k.launch.block
        )
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))
        args = arguments.OwnedArgs(k)
        driver.set_params(k.node, arguments.node_params(k, args, func=change.new.func))
        if not change.pdl_safe:
            serialize.add(int(k.node))
        count += 1
    topology.serialize_inputs(template, serialize)
    return count
