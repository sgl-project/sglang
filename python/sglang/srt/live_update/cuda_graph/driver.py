"""Low-level CUDA driver operations on graph templates and executables.

Edits to a CUgraph template do not change the live CUgraphExec. Push a compatible
template with cuGraphExecUpdate or instantiate a replacement executable.
"""

from __future__ import annotations

import ctypes
import functools
import struct
from dataclasses import dataclass

from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused, Launch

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


def node_snapshot(graph) -> bytes:
    """Copy opaque handles in bulk, without a Python wrapper per node."""
    try:
        get_nodes = _libcuda().cuGraphGetNodes
    except (OSError, AttributeError):
        # Keep CUDA Python as the fallback when the direct binding is absent.
        handles = nodes(graph)
        return struct.pack(f"{len(handles)}P", *map(int, handles))

    n = node_count(graph)
    # One spare slot detects growth between the size and data queries.
    capacity = ctypes.c_size_t(n + 1)
    width = ctypes.sizeof(ctypes.c_void_p)
    buf = bytearray(capacity.value * width)
    err = get_nodes(
        int(graph),
        ctypes.byref(ctypes.c_void_p.from_buffer(buf)),
        ctypes.byref(capacity),
    )
    if err != _SUCCESS:
        raise RuntimeError(f"cuGraphGetNodes: CUDA error {err}")
    if capacity.value != n:
        raise RuntimeError("graph changed while reading its nodes")
    return bytes(memoryview(buf)[: n * width])


def added_nodes(graph, before: bytes) -> list:
    """Preserve the driver's order and wrap only nodes absent from before."""
    after = node_snapshot(graph)
    # CUDA does not promise append order. Only skip a verified identical span.
    if after.startswith(before):
        delta = memoryview(after)[len(before) :].cast("P")
    elif after.endswith(before):
        delta = memoryview(after)[: -len(before)].cast("P")
    else:
        seen = set(memoryview(before).cast("P"))
        delta = (n for n in memoryview(after).cast("P") if n not in seen)
    return [cu.CUgraphNode(n) for n in delta]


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
    """Flat scans must neither miss a child launch nor edit it via its parent."""
    kernels = []
    for node in nodes(graph):
        kind = ok(cu.cuGraphNodeGetType(node), "cuGraphNodeGetType")
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH:
            raise GraphUpdateRefused("flat kernel scan cannot cover a child graph")
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            kernels.append(kernel_node_at(node))
    return kernels


def child_graph(node):
    """Borrow the embedded graph. Its parent node owns it, including on a clone."""
    return ok(cu.cuGraphChildGraphNodeGetGraph(node), "cuGraphChildGraphNodeGetGraph")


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


def set_params(node, params) -> None:
    ok(cu.cuGraphKernelNodeSetParams(node, params), "cuGraphKernelNodeSetParams")


def copy_node_attributes(dst, src) -> None:
    """Copy launch attributes (cluster dimensions, cooperative, PDL, priority, ...) from ``src`` to ``dst``."""
    ok(
        cu.cuGraphKernelNodeCopyAttributes(dst, src),
        "cuGraphKernelNodeCopyAttributes",
    )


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
    lib.cuGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.cuGraphGetNodes.restype = ctypes.c_int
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
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EMPTY:
        return "empty"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_WAIT_EVENT:
        return "event_wait"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EVENT_RECORD:
        return "event_record"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT:
        return "semaphore_wait"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL:
        return "semaphore_signal"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH:
        return "child"
    if t == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_HOST:
        return "host"
    if t == getattr(cu.CUgraphNodeType, "CU_GRAPH_NODE_TYPE_BATCH_MEM_OP", None):
        return "batch_mem_op"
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


def memcpy_params(node):
    return ok(cu.cuGraphMemcpyNodeGetParams(node), "cuGraphMemcpyNodeGetParams")


def _check_linear_copy(p) -> None:
    if (
        p.Height != 1
        or p.Depth != 1
        or not p.WidthInBytes
        or p.srcXInBytes
        or p.dstXInBytes
        or p.srcY
        or p.dstY
        or p.srcZ
        or p.dstZ
        or p.srcLOD
        or p.dstLOD
    ):
        raise ValueError("region memcpy requires a nonempty linear copy")


def check_table_upload(p, src: int, dst: int, size: int) -> None:
    """Only remove the exact H2D node created by the region table helper."""
    _check_linear_copy(p)
    if (
        p.srcMemoryType != cu.CUmemorytype.CU_MEMORYTYPE_HOST
        or p.dstMemoryType != cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
        or int(p.srcHost) != src
        or int(p.dstDevice) != dst
        or p.WidthInBytes != size
    ):
        raise ValueError("region table upload descriptor mismatch")


def host_transfer(p):
    """Return direction, CPU address, GPU address and byte count, or None for D2D."""
    host = cu.CUmemorytype.CU_MEMORYTYPE_HOST
    device = cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
    kinds = p.srcMemoryType, p.dstMemoryType
    if kinds == (device, device):
        return None
    _check_linear_copy(p)
    if kinds == (host, device):
        return "h2d", int(p.srcHost), int(p.dstDevice), int(p.WidthInBytes)
    if kinds == (device, host):
        return "d2h", int(p.dstHost), int(p.srcDevice), int(p.WidthInBytes)
    raise ValueError("unsupported region transfer direction")


@dataclass(frozen=True)
class DeviceCopy:
    src: int
    dst: int
    width: int
    rows: int = 1
    depth: int = 1
    # X (bytes), Y, Z, row pitch (bytes), rows per slice.
    source: tuple = ()
    target: tuple = ()

    def extent(self, layout: tuple) -> int:
        """From the declared base through the last byte, including all gaps."""
        if not layout:
            return self.width
        x, y, z, pitch, height = layout
        if min(layout) < 0 or x + self.width > pitch:
            raise ValueError("region memcpy exceeds row pitch")
        if (z or self.depth > 1 or height) and y + self.rows > height:
            raise ValueError("region memcpy exceeds slice height")
        last_row = (z + self.depth - 1) * height + y + self.rows - 1
        return last_row * pitch + x + self.width


def device_copy(p) -> DeviceCopy:
    """Decode a D2D descriptor. The caller must bind both full spans to known buffers."""
    device = cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
    if p.srcMemoryType != device or p.dstMemoryType != device:
        raise ValueError("region memcpy requires device-to-device memory")
    src, dst, width = int(p.srcDevice), int(p.dstDevice), int(p.WidthInBytes)
    if min(src, dst, width, p.Height, p.Depth) <= 0 or p.srcLOD or p.dstLOD:
        raise ValueError("invalid device memcpy dimensions or base")
    if p.Height == p.Depth == 1:
        _check_linear_copy(p)
        return DeviceCopy(src, dst, width)
    return DeviceCopy(
        src,
        dst,
        width,
        p.Height,
        p.Depth,
        (p.srcXInBytes, p.srcY, p.srcZ, p.srcPitch, p.srcHeight),
        (p.dstXInBytes, p.dstY, p.dstZ, p.dstPitch, p.dstHeight),
    )


def check_local_allocation(ptr: int, size: int) -> None:
    """Check a transient read from the old graph. Never use this to bind a new copy."""
    addr = cu.CUdeviceptr(ptr)
    try:
        owner = ok(
            cu.cuPointerGetAttribute(
                cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_CONTEXT, addr
            ),
            "cuPointerGetAttribute",
        )
        ctx = ok(cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
        base, length = ok(cu.cuMemGetAddressRange(addr), "cuMemGetAddressRange")
    except RuntimeError as exc:
        raise ValueError(f"unverified region memcpy source: {exc}") from exc
    if int(owner) != int(ctx) or not 0 <= ptr - int(base) <= length - size:
        raise ValueError("old region memcpy outside local allocation")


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


def add_memcpy_node(graph, deps: list, params):
    ctx = ok(cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
    return ok(
        cu.cuGraphAddMemcpyNode(graph, deps, len(deps), params, ctx),
        "cuGraphAddMemcpyNode",
    )


def add_empty_node(graph, deps: list):
    return ok(cu.cuGraphAddEmptyNode(graph, deps, len(deps)), "cuGraphAddEmptyNode")


def destroy_node(node) -> None:
    ok(cu.cuGraphDestroyNode(node), "cuGraphDestroyNode")


def destroy_graph(graph) -> None:
    ok(cu.cuGraphDestroy(graph), "cuGraphDestroy")


def as_graph(handle: int):
    return cu.CUgraph(handle)
