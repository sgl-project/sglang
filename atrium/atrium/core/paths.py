"""The paths between locations: what a move costs the busy GPUs it crosses (`cost`) and how fast a load reads
(`rate`), from the PathConfig's weights and rates and each node's role. The topology they assume: a GPU reaches its own
host over C2C, any other GPU of its NVLink fabric over NVLink, and another node's host of its fabric over NVLink,
unless that node's role reads or writes its host over the NICs (PathConfig.host_read_via_nic / host_write_via_nic); a
passive host (`Location.passive`: a host daemon's arena, with no fabric export) is reached over the NICs, from the GPUs
of its own node too, but for reads by a GPU that maps its arenas (`Location.shared`, `.maps_shared`: C2C); a
generation GPU's HBM is read over its NIC with PathConfig.gen_read_via_nic; host to host, and anything between two
NVLink fabrics (`Location.fabric`), goes over the NICs (GPUDirect RDMA for GPU memory).
"""
from .config import GEN, GPU, HOST


def _apart(s, d):
    """Two nodes of two NVLink fabrics: only the NICs join them."""
    return s.node != d.node and s.fabric != d.fabric


def _c2c(h, g):
    """Host location h and GPU location g are joined by C2C: one node, and h not passive. A passive host (a host
    daemon's arena: registered with the NICs only, no fabric export to map) is reached over the NICs even from a GPU
    of its own node."""
    return h.node == g.node and not h.passive


def _c2c_read(h, g):
    """GPU location g reads host location h over C2C: ``_c2c``, or h a passive host whose every arena g's process maps
    (a host daemon's memfd it registered with CUDA: Location.shared, .maps_shared). Writes into such a host stay NIC
    writes (``_c2c``): the mapping is read-only."""
    return _c2c(h, g) or (h.node == g.node and h.shared and g.maps_shared)


def cost(p, node_role, s, d):
    """Cost weight per byte of moving from location s to location d: what the bytes cost the busy GPUs they
    cross, not their time. `p`: the PathConfig; `node_role`: {node: role} (how a node's host is read)."""
    gen_src = s.kind == GPU and s.role == GEN
    if gen_src and d.kind == GPU and p.gen_read_via_nic:
        c = p.w_nic + p.w_gen_hbm  # GPUDirect RDMA out of the gen's HBM: no NVLink egress
    elif s.kind == GPU and d.kind == HOST and _c2c(d, s):
        c = p.w_gen_c2c if gen_src else p.w_ctx_c2c
    elif s.kind == GPU and d.kind == HOST and (node_role.get(d.node) in p.host_write_via_nic or _apart(s, d)
                                               or s.node == d.node):
        c = p.w_nic + (p.w_gen_hbm if gen_src else 0.0)  # (written over the NICs: GPUDirect RDMA)
    elif s.kind == GPU and d.kind == HOST:
        c = (p.w_gen_nvl_out if gen_src else p.w_ctx_nvl_out) + p.w_fabric_host
    elif s.kind == HOST and d.kind == GPU and _c2c_read(s, d):
        c = p.w_ctx_c2c
    elif s.kind == HOST and d.kind == GPU:
        c = (p.w_nic if node_role.get(s.node) in p.host_read_via_nic or _apart(s, d) or s.node == d.node
             else p.w_fabric_host)
    elif s.kind == HOST and d.kind == HOST:
        c = 2 * p.w_nic
    elif _apart(s, d):  # GPU -> GPU over the NICs
        c = p.w_nic + (p.w_gen_hbm if gen_src else 0.0)
    else:  # GPU -> GPU
        c = p.w_gen_nvl_out if gen_src else p.w_ctx_nvl_out
    return c


def rate(p, node_role, s, d):
    """Bytes/s of a load from location s to location d: ranks the copies a load may read."""
    if s is d:
        r = float("inf")
    elif s.kind == GPU and d.kind == GPU and _apart(s, d):
        r = p.nic_gpu_read
    elif s.kind == GPU and d.kind == GPU:
        r = (p.nic_gpu_read if p.gen_read_via_nic else p.gen_nvl_read_cap) if s.role == GEN else p.nvl_read
    elif s.kind == HOST and _c2c_read(s, d):
        r = p.c2c_in
    elif s.kind == HOST:
        r = (p.nic if node_role.get(s.node) in p.host_read_via_nic or _apart(s, d) or s.node == d.node
             else p.fabric_host_read)
    else:
        r = (p.c2c_out if _c2c(d, s) else p.nic if _apart(s, d) or s.node == d.node
             else min(p.nvl_write, p.fabric_host_write))
    return r
