"""CUDA driver calls on graph templates and executables, through cuda-python.

Only this module talks to the driver. A template (CUgraph) is edited node by node and edge by edge. An executable
(CUgraphExec) changes only when a template of the same topology is pushed into it (cuGraphExecUpdate), and is
otherwise replaced by instantiating a template.
"""

from __future__ import annotations

import ctypes
import functools
import math
import struct
from dataclasses import dataclass
from typing import Optional, Sequence

from sglang.srt.live_update.cuda_graph.spec import Launch, LaunchOverride, TemplateArg

try:
    from cuda.bindings import driver as cu
except ImportError:  # pragma: no cover - CPU-only installs plan without the driver
    cu = None

_SUCCESS = 0
_DEFAULT_EDGE = (
    0  # CU_GRAPH_DEPENDENCY_TYPE_DEFAULT; programmatic (PDL) edges have another type
)


def available() -> bool:
    return cu is not None


def ok(ret, what: str = ""):
    err = ret[0]
    if int(err) != _SUCCESS:
        raise RuntimeError(f"{what}: {cu.cuGetErrorName(err)[1].decode()}")
    return None if len(ret) == 1 else ret[1] if len(ret) == 2 else ret[1:]


@functools.lru_cache(maxsize=None)
def func_name(func: int) -> str:
    return ok(cu.cuFuncGetName(cu.CUfunction(func)), "cuFuncGetName").decode()


@functools.lru_cache(maxsize=None)
def param_layout(func: int) -> tuple[tuple[int, int], ...]:
    """(offset, size) of each kernel argument."""
    out, i = [], 0
    while True:
        r = cu.cuFuncGetParamInfo(cu.CUfunction(func), i)
        if int(r[0]) != _SUCCESS:
            return tuple(out)
        out.append((int(r[1]), int(r[2])))
        i += 1


def func_module(func: int) -> int:
    """The CUmodule ``func`` was loaded from. Not cached: a module unloaded and another loaded may reuse handles."""
    return int(ok(cu.cuFuncGetModule(cu.CUfunction(func)), "cuFuncGetModule"))


def forget_functions() -> None:
    """Drop what is cached per CUfunction handle; call after unloading a module, whose handles may be reused."""
    func_name.cache_clear()
    param_layout.cache_clear()


def func_attr(func: int, name: str) -> int:
    attr = getattr(cu.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + name)
    return int(
        ok(cu.cuFuncGetAttribute(attr, cu.CUfunction(func)), "cuFuncGetAttribute")
    )


def node_count(graph) -> int:
    return int(ok(cu.cuGraphGetNodes(graph, 0), "cuGraphGetNodes")[1])


def nodes(graph) -> list:
    n = node_count(graph)
    return list(ok(cu.cuGraphGetNodes(graph, n), "cuGraphGetNodes")[0]) if n else []


@dataclass
class KernelNode:
    node: object  # CUgraphNode of a template
    params: object  # CUDA_KERNEL_NODE_PARAMS read from it; its kernelParams die on the next SetParams

    @property
    def func(self) -> int:
        return int(self.params.func)

    @property
    def name(self) -> str:
        return func_name(self.func)

    @property
    def launch(self) -> Launch:
        p = self.params
        return Launch(
            grid=(p.gridDimX, p.gridDimY, p.gridDimZ),
            block=(p.blockDimX, p.blockDimY, p.blockDimZ),
            smem=p.sharedMemBytes,
        )


def kernel_nodes(graph) -> list[KernelNode]:
    kernel = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
    return [
        KernelNode(
            x, ok(cu.cuGraphKernelNodeGetParams(x), "cuGraphKernelNodeGetParams")
        )
        for x in nodes(graph)
        if ok(cu.cuGraphNodeGetType(x), "cuGraphNodeGetType") == kernel
    ]


def edges(graph) -> list[tuple[object, object, object]]:
    """(from, to, CUgraphEdgeData) of every edge."""
    n = ok(cu.cuGraphGetEdges(graph, 0), "cuGraphGetEdges")[-1]
    if not n:
        return []
    frm, to, data, _ = ok(cu.cuGraphGetEdges(graph, n), "cuGraphGetEdges")
    return list(zip(frm, to, data))


def is_programmatic(edge_data) -> bool:
    return int(edge_data.type) != _DEFAULT_EDGE


def pdl_signature(data) -> tuple[int, int, int]:
    """Bind both CUDA ports as well as the dependency type to the canary."""
    if int(data.type) != int(
        cu.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    ):
        raise ValueError("unsupported graph dependency type")
    return int(data.type), int(data.from_port), int(data.to_port)


def remove_edge(graph, frm, to, data) -> None:
    ok(
        cu.cuGraphRemoveDependencies(graph, [frm], [to], [data], 1),
        "cuGraphRemoveDependencies",
    )


def add_edge(graph, frm, to, data=None) -> None:
    ok(
        cu.cuGraphAddDependencies(
            graph, [frm], [to], None if data is None else [data], 1
        ),
        "cuGraphAddDependencies",
    )


@dataclass(frozen=True)
class ScratchOffset:
    offset: int


_FIELD_WIDTH = {
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "pad32": 4,
    "size": 8,
    "null": 8,
    "scratch": 8,
}


def _template_field(slot, raw, pointers, scratch, bound):
    if type(slot) is int:
        if not 0 <= slot < len(pointers) or raw != pointers[slot].to_bytes(8, "little"):
            raise ValueError("template pointer mismatch")
        bound.add(slot)
        return slot
    if slot == "scratch":
        ptr = int.from_bytes(raw, "little")
        if len(raw) != 8 or not scratch[0] <= ptr < scratch[1]:
            raise ValueError("template pointer outside scratch")
        return ScratchOffset(ptr - scratch[0])
    if (
        (slot == "scalar" and len(raw) in (1, 2, 4))
        or (slot in ("u8", "u16", "u32") and len(raw) == _FIELD_WIDTH[slot])
        or (slot == "pad32" and raw == bytes(4))
        or (slot == "null" and raw == bytes(8))
        or (
            slot == "size"
            and len(raw) == 8
            and 0 < int.from_bytes(raw, "little") <= 0x7FFFFFFF
        )
    ):
        return raw
    raise ValueError("unexpected scalar, pointer or opaque template argument")


def _bind_field(value, pointers, scratch):
    if isinstance(value, bytes):
        return value
    if isinstance(value, int):
        return pointers[value].to_bytes(8, "little")
    if isinstance(value, ScratchOffset):
        if not scratch:
            raise ValueError("missing template scratch")
        return (scratch + value.offset).to_bytes(8, "little")
    return b"".join(_bind_field(v, pointers, scratch) for v in value)


class OwnedArgs:
    """A kernelParams array that owns copies of a node's argument bytes."""

    __slots__ = ("_bufs", "_ptrs")

    def __init__(self, k: KernelNode):
        layout = param_layout(k.func)
        kp = int(k.params.kernelParams)
        if not kp or not layout:
            raise ValueError(f"{k.name}: only kernelParams-form nodes are supported")
        ptrs = (ctypes.c_void_p * len(layout)).from_address(kp)
        self._init_bytes(
            tuple(ctypes.string_at(ptrs[i], size) for i, (_, size) in enumerate(layout))
        )

    def _init_bytes(self, bufs: tuple[bytes, ...]) -> None:
        # The driver reads the ABI size, not a C string. Hold the immutable
        # byte copies directly; never index c_char_p (it would stop at NUL).
        self._bufs = bufs
        self._ptrs = (ctypes.c_char_p * len(bufs))(*bufs)

    def template(
        self,
        schema: tuple[TemplateArg, ...],
        pointers: tuple[int, ...],
        *,
        scratch: tuple[int, int] = (0, 0),
        chain_bound: Optional[set[int]] = None,
    ) -> tuple:
        """Check a declared ABI. Never infer pointers by scanning for matching bits."""
        if len(schema) != len(self._bufs):
            raise ValueError("template argument count mismatch")
        values = []
        bound = set() if chain_bound is None else chain_bound
        for slot, raw in zip(schema, self._bufs):
            if not isinstance(slot, tuple):
                values.append(_template_field(slot, raw, pointers, scratch, bound))
                continue
            fields, pos, alignment = [], 0, 1
            for index, tag in enumerate(slot):
                if tag == "align8":
                    # Only an explicitly declared 4-byte ABI gap before an
                    # 8-aligned field, or tail padding on an 8-aligned struct.
                    nxt = slot[index + 1] if index + 1 < len(slot) else None
                    align = (
                        alignment
                        if nxt is None
                        else (8 if type(nxt) is int else _FIELD_WIDTH.get(nxt))
                    )
                    if pos % 8 != 4 or align != 8:
                        raise ValueError("invalid template struct alignment gap")
                    fields.append(bytes(4))
                    pos += 4
                    continue
                width = 8 if type(tag) is int else _FIELD_WIDTH.get(tag)
                if not width or pos % width or pos + width > len(raw):
                    raise ValueError("invalid template struct field or alignment")
                alignment = max(width, alignment)
                if (
                    pos % 8 == 0
                    and pos + 8 <= len(raw)
                    and type(tag) is not int
                    and tag != "scratch"
                ):
                    word = int.from_bytes(raw[pos : pos + 8], "little")
                    if word in pointers or scratch[0] <= word < scratch[1]:
                        raise ValueError("undeclared struct pointer")
                fields.append(
                    _template_field(
                        tag, raw[pos : pos + width], pointers, scratch, bound
                    )
                )
                pos += width
            if not fields or pos != len(raw):
                raise ValueError("template does not cover entire struct")
            values.append(tuple(fields))
        if chain_bound is None and len(bound) != len(pointers):
            raise ValueError("template does not bind all region tensors")
        return tuple(values)

    @classmethod
    def bind_template(
        cls, values: tuple, pointers: tuple[int, ...], *, scratch: int = 0
    ) -> OwnedArgs:
        """Create a separate pointer array for each site, sharing only immutable literals."""
        args = cls.__new__(cls)
        args._init_bytes(tuple(_bind_field(v, pointers, scratch) for v in values))
        return args

    @property
    def address(self) -> int:
        return ctypes.addressof(self._ptrs)

    def activation_shape(self) -> tuple[int, int]:
        """Decode the dense ActivationParams ABI in elementwise/activation.cuh. Never dereference device pointers."""
        if len(self._bufs) != 1 or len(self._bufs[0]) != 64:
            raise ValueError("unknown ActivationParams layout")
        src, dst, hidden, rows, experts, _, _, ids, padded, _ = struct.unpack(
            "<QQIIQIfQQI4x", self._bufs[0]
        )
        if (
            not (src and dst and hidden and rows)
            or src == dst
            or experts
            or ids
            or padded
        ):
            raise ValueError("expected a dense out-of-place activation")
        return rows, 2 * hidden

    def flat_arguments(self, slots: dict[int, int]) -> tuple:
        """Normalize direct tensor pointers, keeping the exact bytes of scalar arguments."""
        result = []
        for raw in self._bufs:
            if len(raw) > 8:
                raise ValueError("stage requires flat pointer/scalar arguments")
            slot = slots.get(int.from_bytes(raw, "little")) if len(raw) == 8 else None
            result.append(raw if slot is None else slot)
        return tuple(result)

    def bindings(
        self, slots: dict[int, int], *, scratch: tuple[int, int] = (0, 0)
    ) -> tuple:
        """Positions of directly embedded tensor pointers, including pointers inside by-value structs.

        This is a consistency check for trusted out launchers, not inference of a kernel's read/write set.
        """
        matches = []
        for i, raw in enumerate(self._bufs):
            for j in range(0, len(raw) - 7, 8):
                value = int.from_bytes(raw[j : j + 8], "little")
                if value in slots:
                    matches.append((i, j, slots[value]))
                elif scratch[0] <= value < scratch[1]:
                    matches.append((i, j, ("scratch", value - scratch[0])))
        return tuple(matches)

    def normalized(
        self, slots: dict[int, int], *, scratch: tuple[int, int] = (0, 0)
    ) -> tuple:
        """Keep scalar and opaque argument bytes, masking only known tensor addresses."""
        bindings = self.bindings(slots, scratch=scratch)
        raw = [bytearray(b) for b in self._bufs]
        for i, offset, _ in bindings:
            raw[i][offset : offset + 8] = bytes(8)
        return bindings, tuple(bytes(b) for b in raw)


def swap_incompatibilities(
    old_func: int,
    new_func: int,
    *,
    name: str = "",
    smem: int = 0,
    block: Optional[tuple[int, int, int]] = None,
) -> list[str]:
    """Why a node captured for ``old_func`` cannot be repointed at ``new_func``; empty when ABI and hardware
    limits match. Checked before any repointed launch (both ``probe.canary`` and ``CudaGraphUpdater._gate``)."""
    label = name or func_name(new_func)
    reasons = []
    if param_layout(old_func) != param_layout(new_func):
        reasons.append(
            f"{label}: argument layout {param_layout(old_func)} -> {param_layout(new_func)}"
        )
    dims = ("WIDTH", "HEIGHT", "DEPTH")
    if [func_attr(old_func, f"REQUIRED_CLUSTER_{d}") for d in dims] != [
        func_attr(new_func, f"REQUIRED_CLUSTER_{d}") for d in dims
    ]:
        reasons.append(f"{label}: compile-time cluster shape differs")
    if smem > func_attr(new_func, "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
        reasons.append(f"{label}: nodes need {smem} B of dynamic shared memory")
    if block is not None and math.prod(block) > func_attr(
        new_func, "MAX_THREADS_PER_BLOCK"
    ):
        reasons.append(f"{label}: block {block} exceeds its thread limit")
    return reasons


def node_params(
    k: KernelNode,
    args: OwnedArgs,
    *,
    func: Optional[int] = None,
    launch: Optional[LaunchOverride] = None,
):
    """CUDA_KERNEL_NODE_PARAMS for ``k`` with its arguments from ``args``, another function, or another launch."""
    src = k.params
    p = cu.CUDA_KERNEL_NODE_PARAMS()
    p.func = cu.CUfunction(func if func is not None else int(src.func))
    resolved = launch.resolve(k.launch) if launch is not None else k.launch
    p.gridDimX, p.gridDimY, p.gridDimZ = resolved.grid
    p.blockDimX, p.blockDimY, p.blockDimZ = resolved.block
    p.sharedMemBytes = resolved.smem
    p.kernelParams = args.address
    p.extra = 0
    return p


def set_params(node, params) -> None:
    ok(cu.cuGraphKernelNodeSetParams(node, params), "cuGraphKernelNodeSetParams")


def copy_node_attributes(dst, src) -> None:
    """Copy launch attributes (cluster dimensions, cooperative, PDL, priority, ...) from ``src`` to ``dst``."""
    ok(
        cu.cuGraphKernelNodeCopyAttributes(dst, src),
        "cuGraphKernelNodeCopyAttributes",
    )


def add_copy_after(graph, k: KernelNode, args: OwnedArgs):
    """Add a copy of ``k`` that runs right after it and inherits its out-edges."""
    outs = [(f, t, d) for f, t, d in edges(graph) if int(f) == int(k.node)]
    for f, t, d in outs:
        remove_edge(graph, f, t, d)
    copy = ok(
        cu.cuGraphAddKernelNode(graph, [k.node], 1, node_params(k, args)),
        "cuGraphAddKernelNode",
    )
    copy_node_attributes(copy, k.node)
    for _, t, d in outs:
        add_edge(graph, copy, t, d)
    return copy


def serialize_inputs(graph, node) -> int:
    """Turn the programmatic in-edges of ``node`` into full dependencies; returns how many changed."""
    n = 0
    for f, t, d in edges(graph):
        if int(t) == int(node) and is_programmatic(d):
            remove_edge(graph, f, t, d)
            add_edge(graph, f, t)
            n += 1
    return n


class _UpdateResultInfo(ctypes.Structure):
    _fields_ = [
        ("result", ctypes.c_int),
        ("errorNode", ctypes.c_void_p),
        ("errorFromNode", ctypes.c_void_p),
    ]


@functools.lru_cache(maxsize=None)
def _libcuda():
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuGraphExecUpdate_v2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_UpdateResultInfo),
    ]
    lib.cuGraphExecUpdate_v2.restype = ctypes.c_int
    lib.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cuGraphLaunch.restype = ctypes.c_int
    return lib


def exec_update(graph_exec: int, template) -> tuple[bool, str]:
    """Push ``template`` into ``graph_exec``. On failure the executable is unchanged; the result names the reason."""
    info = _UpdateResultInfo(result=-1)
    err = _libcuda().cuGraphExecUpdate_v2(
        int(graph_exec), int(template), ctypes.byref(info)
    )
    name = (
        cu.CUgraphExecUpdateResult(info.result).name
        if info.result >= 0
        else f"result {info.result}"
    )
    return err == _SUCCESS and info.result == 0, name


def instantiate(template) -> int:
    return int(ok(cu.cuGraphInstantiate(template, 0), "cuGraphInstantiate"))


def launch(graph_exec: int, stream: int) -> None:
    err = _libcuda().cuGraphLaunch(graph_exec, stream)
    if err != _SUCCESS:
        raise RuntimeError(
            f"cuGraphLaunch: {cu.cuGetErrorName(cu.CUresult(err))[1].decode()}"
        )


def destroy_exec(graph_exec: int) -> None:
    ok(cu.cuGraphExecDestroy(cu.CUgraphExec(graph_exec)), "cuGraphExecDestroy")


def clone(graph):
    return ok(cu.cuGraphClone(graph), "cuGraphClone")


def find_in_clone(orig_node, cloned_graph):
    """The node in ``cloned_graph`` cloned from ``orig_node``."""
    return ok(
        cu.cuGraphNodeFindInClone(orig_node, cloned_graph), "cuGraphNodeFindInClone"
    )


def capturing_graph(stream: int):
    """The live ``CUgraph`` being captured on ``stream``, or None if ``stream`` is not capturing."""
    res = ok(cu.cuStreamGetCaptureInfo(cu.CUstream(stream)), "cuStreamGetCaptureInfo")
    status = res[0]
    if int(status) != int(cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE):
        return None
    return res[2]


def node_kind(node) -> str:
    t = ok(cu.cuGraphNodeGetType(node), "cuGraphNodeGetType")
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
        return "kernel"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET:
        return "memset"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY:
        return "memcpy"
    if t in (
        cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EMPTY,
        cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_WAIT_EVENT,
        cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EVENT_RECORD,
    ):
        return "sync"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_HOST:
        return "host"
    return f"other ({t})"


def is_kernel_node(node) -> bool:
    return node_kind(node) == "kernel"


def kernel_node_at(node) -> KernelNode:
    """Read ``KernelNode`` parameters from a single ``CUgraphNode`` handle."""
    return KernelNode(
        node, ok(cu.cuGraphKernelNodeGetParams(node), "cuGraphKernelNodeGetParams")
    )


def memset_params(node):
    return ok(cu.cuGraphMemsetNodeGetParams(node), "cuGraphMemsetNodeGetParams")


def set_memset_params(node, params) -> None:
    ok(cu.cuGraphMemsetNodeSetParams(node, params), "cuGraphMemsetNodeSetParams")


def add_kernel_node(graph, deps: list, params):
    return ok(
        cu.cuGraphAddKernelNode(graph, deps, len(deps), params),
        "cuGraphAddKernelNode",
    )


def add_memset_node(graph, deps: list, params):
    ctx = ok(cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
    return ok(
        cu.cuGraphAddMemsetNode(graph, deps, len(deps), params, ctx),
        "cuGraphAddMemsetNode",
    )


def destroy_node(node) -> None:
    ok(cu.cuGraphDestroyNode(node), "cuGraphDestroyNode")


def ordered_schedule(graph, subset) -> tuple:
    """Return a unique kernel order, the consecutive edges and any extra waits.

    An extra edge is NOT assumed redundant (particularly with PDL). Only a
    separately verified new capture can authorize its removal on a clone.
    """
    by_id = {int(n): n for n in subset}
    if not by_id or any(not is_kernel_node(n) for n in by_id.values()):
        raise ValueError("schedule requires a nonempty kernel region")
    incoming = dict.fromkeys(by_id, 0)
    outgoing = {i: [] for i in by_id}
    ext_in, ext_out = set(), set()
    internal = {}
    for f, t, d in edges(graph):
        a, b = int(f), int(t)
        if a in by_id and b in by_id:
            if (a, b) in internal:
                raise ValueError("parallel schedule edges")
            if is_programmatic(d):
                pdl_signature(d)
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
    for edge in edges(graph):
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
        if node_kind(n) not in ("kernel", "memset"):
            raise ValueError("op recorded a node that is neither kernel nor memset")
        by_id[int(n)] = n
    if len(subset) == 1:
        return [subset[0]]
    nxt: dict[int, int] = {}
    has_in: set[int] = set()
    ext_in: set[int] = set()
    ext_out: set[int] = set()
    for f, t, _ in edges(graph) if incident is None else incident:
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
    for f, t, d in edges(graph):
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
        if d is not None and is_programmatic(d):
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
            destroy_node(n)
    chains = [_add_chain(graph, specs) for _, specs in replacements]
    for src, dst, f, t, data in boundary:
        pred = f if src is None else chains[src][-1]
        succ = t if dst is None else chains[dst][0]
        add_edge(graph, pred, succ, data)
    return chains


def _add_chain(graph, new_specs: Sequence) -> list:
    created: list = []
    for i, spec in enumerate(new_specs):
        pdl = getattr(spec, "incoming_pdl", None)
        if pdl is not None:
            if not i or spec.kind != "kernel" or new_specs[i - 1].kind != "kernel":
                raise ValueError("PDL requires two adjacent kernels inside the chain")
            pdl_signature(pdl)
        deps = [created[-1]] if created else []
        if spec.kind == "kernel":
            n = add_kernel_node(graph, deps if pdl is None else [], spec.params)
            if spec.src_node is not None:
                copy_node_attributes(n, spec.src_node)
            if pdl is not None:
                add_edge(graph, created[-1], n, pdl)
        elif spec.kind == "memset":
            n = add_memset_node(graph, deps, spec.params)
        else:
            raise ValueError(f"unsupported spliced node kind: {spec.kind}")
        created.append(n)
    return created


def linear_kernel_nodes(graph) -> list[KernelNode]:
    """Return all nodes of a single-stream throwaway capture in exact launch order.

    Raises ``ValueError`` if the graph contains non-kernel nodes (e.g. memset/memcpy) or branches.
    """
    ordered = ordered_subgraph_nodes(graph, nodes(graph))
    if any(node_kind(n) != "kernel" for n in ordered):
        raise ValueError("re-launched op recorded a non-kernel node")
    return [kernel_node_at(n) for n in ordered]


def destroy_graph(graph) -> None:
    ok(cu.cuGraphDestroy(graph), "cuGraphDestroy")


def as_graph(handle: int):
    return cu.CUgraph(handle)
