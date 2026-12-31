"""The NVLink fabric domains of the directory's locations, from the participants' hellos (``platform`` ``fabric``:
atrium.platform.topology ``hello_facts``). The core prices paths between two domains as NIC paths (core/paths.py)."""
from atrium.core.config import HOST


def assign_fabric(locs, parts) -> bool:
    """Each location takes its node's domain when every participant declared one. Otherwise every location stays in
    the one default domain, as before the field existed (a participant that cannot tell, or an older one).

    A node one of whose participants says ``host_fabric`` False is a node whose host memory other nodes cannot map
    (its EGM is off). Its host location gets a domain of its own, ``host:<node>`` (its node id), whether or not the
    nodes' domains are known; its GPUs keep the node's domain. The core then prices that host from other nodes as a
    NIC path (paths._apart), its node's GPUs reach it over C2C as before, and the READY's arena entries carry that
    domain, so the ranks read and write it over the NIC. True when the
    READY must carry the domains: every node's is known, or a host has one of its own."""
    dom, closed, known = {}, set(), True
    for p in parts:
        plat = p.platform or {}
        f = plat.get("fabric")
        if f is None:
            known = False
        else:
            dom.setdefault(p.node, str(f))
        if plat.get("host_fabric") is False:
            closed.add(p.node)
    if not known and not closed:
        return False
    for loc in locs:
        if loc.kind == HOST and loc.node in closed:
            loc.fabric = f"host:{loc.node}"
        elif known:
            loc.fabric = dom.get(loc.node, loc.fabric)
    return True
