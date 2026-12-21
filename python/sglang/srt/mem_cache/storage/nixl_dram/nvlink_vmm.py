"""CUDA virtual-memory helpers for the NVLink transport of the DRAM cache tier (``nixl_dram``; v2 multi-stream).

Owner side (the pool service): pinned host memory on one NUMA node from ``cuMemCreate`` (location HOST_NUMA), created
in chunks and exported as 64-byte fabric handles. It needs ``cuInit`` only: no CUDA context, no GPU memory.

Importer side (a prefill stage): import the handles, map the chunks back to back into one reserved address range with
access for this process's GPU, and copy between the process's own pinned host memory and that range with
``cudaMemcpyBatchAsync`` (host memory to host memory; the GPU only routes the copy over NVLink).

v2 Multi-Stream Concurrent NVLink Copy:
- Replaces the single serialized thread-local CUDA stream with a per-thread pool of ``copy_streams`` non-blocking
  CUDA streams (default 8 via ``SGLANG_HICACHE_NVL3_COPY_STREAMS=8``), one stream per remote L3 shard
  (``shard_idx % copy_streams``), with single batch sync via ``wait_many()``.
- Preserves CUDA primary context binding via ``cuCtxSetCurrent`` + ``cudaSetDevice`` on every worker thread.
- Performs explicit error checking on every ``cudaMemcpyBatchAsync``, ``cudaStreamSynchronize``, ``cudaStreamQuery``,
  ``cudaStreamCreateWithFlags``, and ``cudaStreamDestroy``.
- Safe fallback to single-stream when ``copy_streams <= 1``.

Like nixl_dram_client.py this file imports only the standard library, numpy and cuda.bindings (the last two lazily),
so that it also runs on its own next to the pool service.
"""

import ctypes
import glob
import os
import platform
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

GIB, MIB = 1 << 30, 1 << 20
FABRIC_HANDLE_BYTES = 64
HOST_GRANULARITY = (
    2 * MIB
)  # granularity of host-NUMA allocations on this driver (checked at create)
CUDA_NOT_READY = 600  # cudaErrorNotReady
CUDA_ALREADY_REGISTERED = 712  # cudaErrorHostMemoryAlreadyRegistered
DEFAULT_COPY_STREAMS = 8


def resolve_copy_streams(copy_streams: Optional[int] = None) -> int:
    """Resolve effective copy stream count (>= 1). ``SGLANG_HICACHE_NVL3_COPY_STREAMS`` overrides when set."""
    if copy_streams is None:
        raw = os.environ.get("SGLANG_HICACHE_NVL3_COPY_STREAMS", "")
        if raw.strip():
            copy_streams = int(raw)
        else:
            copy_streams = DEFAULT_COPY_STREAMS
    n = int(copy_streams)
    return 1 if n <= 1 else n


class VmmError(RuntimeError):
    pass


_drv = None
_drv_lock = threading.Lock()


def drv():
    """cuda.bindings' driver module after cuInit (which creates no context)."""
    global _drv
    with _drv_lock:
        if _drv is None:
            try:
                from cuda.bindings import driver as d
            except Exception:  # older package layout
                from cuda import cuda as d
            _ok(d, d.cuInit(0)[0], "cuInit")
            _drv = d
    return _drv


def _name(err) -> str:
    return str(err).split(".")[-1].split(":")[0]


def _ok(d, err, what: str):
    if err != d.CUresult.CUDA_SUCCESS:
        raise VmmError(f"{what}: {_name(err)}")


def _host_numa_prop(d, numa: int, export: bool):
    p = d.CUmemAllocationProp()
    p.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    p.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    p.location.id = numa
    if export:
        p.requestedHandleTypes = d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    return p


def _access(d, loc_type, loc_id: int):
    a = d.CUmemAccessDesc()
    a.location.type = loc_type
    a.location.id = loc_id
    a.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    return a


def gpus_by_numa() -> List[Tuple[int, int]]:
    """[(CUDA device index, host NUMA node)] for every GPU this process sees; no context is created."""
    d = drv()
    err, n = d.cuDeviceGetCount()
    _ok(d, err, "cuDeviceGetCount")
    out = []
    for i in range(n):
        dev = d.cuDeviceGet(i)[1]
        numa = d.cuDeviceGetAttribute(
            d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev
        )[1]
        out.append((i, int(numa)))
    return out


def has_context(device: int) -> bool:
    """Whether this process holds an active primary CUDA context on the device (asking creates none)."""
    d = drv()
    err, _flags, active = d.cuDevicePrimaryCtxGetState(d.cuDeviceGet(device)[1])
    _ok(d, err, f"cuDevicePrimaryCtxGetState(device {device})")
    return bool(active)


_NR_MOVE_PAGES = {"aarch64": 239, "x86_64": 279}


def page_nodes(ptr: int, size: int, samples: int = 64) -> List[int]:
    """NUMA nodes of up to `samples` pages spread evenly over [ptr, ptr + size) (move_pages in query mode: nothing
    moves). A page that is not present, or a kernel that refuses the query, gives a negative number."""
    nr = _NR_MOVE_PAGES.get(platform.machine())
    page = os.sysconf("SC_PAGE_SIZE")
    first, last = ptr // page, (ptr + size - 1) // page
    n = max(1, min(samples, last - first + 1))
    pages = (ctypes.c_void_p * n)(
        *[(first + (last - first) * i // max(1, n - 1)) * page for i in range(n)]
    )
    status = (ctypes.c_int * n)(*([-1] * n))
    if nr is None:
        return list(status)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(
        ctypes.c_long(nr),
        ctypes.c_int(0),
        ctypes.c_ulong(n),
        pages,
        None,
        status,
        ctypes.c_int(0),
    )
    return [-1] * n if rc != 0 else list(status)


def route_gpu(numa: int) -> Optional[int]:
    """The GPU that traffic to host memory of this NUMA node passes through: the first GPU of the node (measured in
    the stage-0 probe and again in stage 2)."""
    for i, n in gpus_by_numa():
        if n == numa:
            return i
    return None


# ---------------------------------------------------------------------------------------------------- owner
class OwnerPool:
    """Fabric-exported pinned host memory on one NUMA node, in chunks of at most ``chunk_bytes`` (each chunk one
    cuMemCreate; no object of the tier may cross a chunk, so chunk_bytes must be a multiple of the slab)."""

    def __init__(self, nbytes: int, numa: int, chunk_bytes: int, export: bool = True):
        d = drv()
        if nbytes % HOST_GRANULARITY or chunk_bytes % HOST_GRANULARITY:
            raise VmmError(
                f"pool ({nbytes} B) and chunk ({chunk_bytes} B) must be multiples of {HOST_GRANULARITY} B"
            )
        self.nbytes, self.numa, self.chunk_bytes = nbytes, numa, chunk_bytes
        self.handles, self.fabric, self.chunks = [], [], []
        self.host_addr = None
        prop = _host_numa_prop(d, numa, export)
        try:
            g = int(
                d.cuMemGetAllocationGranularity(
                    prop,
                    d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )[1]
            )
        except Exception:
            g = HOST_GRANULARITY
        self.granularity = g or HOST_GRANULARITY
        t0 = time.monotonic()
        try:
            off = 0
            while off < nbytes:
                n = min(chunk_bytes, nbytes - off)
                err, h = d.cuMemCreate(n, prop, 0)
                _ok(
                    d,
                    err,
                    f"cuMemCreate of {n} B on host NUMA node {numa} (chunk {len(self.chunks)}, {off} B created)",
                )
                self.handles.append(h)
                self.chunks.append((off, n))
                if export:
                    err, x = d.cuMemExportToShareableHandle(
                        h, d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
                    )
                    _ok(d, err, "cuMemExportToShareableHandle (fabric)")
                    self.fabric.append(
                        ctypes.string_at(x.getPtr(), FABRIC_HANDLE_BYTES)
                    )
                off += n
        except BaseException:
            self.free()
            raise
        self.create_s = time.monotonic() - t0

    def map_host(self) -> int:
        """Map the pool into this process for CPU access only (no context needed); returns the address."""
        d = drv()
        if self.host_addr is None:
            err, addr = d.cuMemAddressReserve(self.nbytes, self.granularity, 0, 0)
            _ok(d, err, "cuMemAddressReserve")
            addr = int(addr)
            try:
                for (off, n), h in zip(self.chunks, self.handles):
                    _ok(d, d.cuMemMap(addr + off, n, 0, h, 0)[0], "cuMemMap")
                host = _access(d, d.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST, 0)
                _ok(
                    d,
                    d.cuMemSetAccess(addr, self.nbytes, [host], 1)[0],
                    "cuMemSetAccess (host)",
                )
            except BaseException:
                d.cuMemUnmap(addr, self.nbytes)
                d.cuMemAddressFree(addr, self.nbytes)
                raise
            self.host_addr = addr
        return self.host_addr

    def free(self) -> float:
        d = drv()
        t0 = time.monotonic()
        if self.host_addr is not None:
            d.cuMemUnmap(self.host_addr, self.nbytes)
            d.cuMemAddressFree(self.host_addr, self.nbytes)
            self.host_addr = None
        errs = [_name(d.cuMemRelease(h)[0]) for h in self.handles]
        self.handles, self.fabric, self.chunks = [], [], []
        bad = [e for e in errs if e != "CUDA_SUCCESS"]
        if bad:
            raise VmmError(
                f"cuMemRelease: {bad[:3]} ({len(bad)} of {len(errs)} chunks)"
            )
        return time.monotonic() - t0


class RouteContext:
    """A CUDA context held on one GPU and nothing else (about 0.57 GiB of that GPU's memory). A pool service on a node
    whose GPUs run no CUDA process holds one on its NUMA node's first GPU: traffic to the pool passes through that
    GPU and is 2.5-2.8x faster when the GPU has a context of any process."""

    def __init__(self, device: int):
        d = drv()
        self.device = device
        self.dev = d.cuDeviceGet(device)[1]
        err, self.ctx = d.cuDevicePrimaryCtxRetain(self.dev)
        _ok(d, err, f"cuDevicePrimaryCtxRetain(device {device})")

    def release(self):
        if self.ctx is not None:
            drv().cuDevicePrimaryCtxRelease(self.dev)
            self.ctx = None


# -------------------------------------------------------------------------------------------------- runtime
class _Loc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Attr(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _Loc),
        ("dstLocHint", _Loc),
        ("flags", ctypes.c_uint),
    ]


_rt = None


def _cudart_names() -> List[str]:
    names = ["libcudart.so.13", "libcudart.so"]
    try:
        import site

        roots = list(site.getsitepackages())
    except Exception:
        roots = []
    for root in roots:
        names += sorted(
            glob.glob(os.path.join(root, "nvidia", "*", "lib", "libcudart.so*"))
        )
    return names


def cudart():
    global _rt
    if _rt is None:
        last = None
        for name in _cudart_names():
            try:
                lib = ctypes.CDLL(name)
                fn = lib.cudaMemcpyBatchAsync
            except (OSError, AttributeError) as e:
                last = e
                continue
            v, p, z, i = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_int,
            )
            fn.restype, fn.argtypes = (
                i,
                [v, v, v, z, v, v, z, v],
            )  # dsts, srcs, sizes, count, attrs, attrIdxs, numAttrs, stream
            lib.cudaGetErrorString.restype, lib.cudaGetErrorString.argtypes = (
                ctypes.c_char_p,
                [i],
            )
            lib.cudaGetLastError.restype = i
            lib.cudaSetDevice.restype, lib.cudaSetDevice.argtypes = i, [i]
            lib.cudaGetDevice.restype, lib.cudaGetDevice.argtypes = (
                i,
                [ctypes.POINTER(i)],
            )
            lib.cudaDeviceSynchronize.restype = i
            (
                lib.cudaStreamCreateWithFlags.restype,
                lib.cudaStreamCreateWithFlags.argtypes,
            ) = i, [p, ctypes.c_uint]
            lib.cudaStreamDestroy.restype, lib.cudaStreamDestroy.argtypes = i, [v]
            lib.cudaStreamQuery.restype, lib.cudaStreamQuery.argtypes = i, [v]
            lib.cudaStreamSynchronize.restype, lib.cudaStreamSynchronize.argtypes = (
                i,
                [v],
            )
            lib.cudaHostRegister.restype, lib.cudaHostRegister.argtypes = (
                i,
                [v, z, ctypes.c_uint],
            )
            lib.cudaHostUnregister.restype, lib.cudaHostUnregister.argtypes = i, [v]
            _rt = lib
            break
        if _rt is None:
            raise VmmError(
                f"libcudart with cudaMemcpyBatchAsync is not available: {last}"
            )
    return _rt


def _rt_err(rc: int) -> str:
    """The error's text; also clears the runtime's sticky last error, which would fail PyTorch's next CUDA call."""
    lib = cudart()
    raw = lib.cudaGetErrorString(rc)
    msg = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
    lib.cudaGetLastError()
    return f"rc={rc} {msg}"


def host_register(
    ptr: int, size: int, chunk_bytes: int = 256 * GIB
) -> List[Tuple[int, int]]:
    """cudaHostRegister [ptr, ptr + size) in pieces of at most chunk_bytes, as SGLang's host pools do; returns the
    pieces registered here. A piece that is already registered (the host cache pins its own pools) is left alone."""
    lib, done, off = cudart(), [], 0
    while off < size:
        n = min(chunk_bytes, size - off)
        rc = lib.cudaHostRegister(ptr + off, n, 0)
        if rc == 0:
            done.append((ptr + off, n))
        elif rc == CUDA_ALREADY_REGISTERED:
            lib.cudaGetLastError()
        else:
            msg = _rt_err(rc)
            host_unregister(done)
            raise VmmError(f"cudaHostRegister of {n} B at offset {off}: {msg}")
        off += n
    return done


def host_unregister(ranges: Sequence[Tuple[int, int]]):
    lib = cudart()
    for ptr, _ in ranges:
        rc = lib.cudaHostUnregister(ptr)
        if rc:
            _rt_err(rc)


# ------------------------------------------------------------------------------------------------- importer
class Mapping:
    __slots__ = ("addr", "nbytes", "handles", "chunks", "map_s")

    def __init__(self, addr, nbytes, handles, chunks, map_s):
        self.addr, self.nbytes, self.handles, self.chunks, self.map_s = (
            addr,
            nbytes,
            handles,
            chunks,
            map_s,
        )


class Importer:
    """One process's view of fabric-exported pools and its copies to and from them.

    v2 multi-stream concurrent NVLink copy:
      - Each worker thread binds the importer's primary CUDA context (``cuCtxSetCurrent`` + ``cudaSetDevice``)
        and lazily creates up to ``num_copy_streams`` non-blocking CUDA streams (default 8 via
        ``SGLANG_HICACHE_NVL3_COPY_STREAMS``), mapping remote shard ``shard_idx`` to
        ``stream[shard_idx % num_copy_streams]``.
      - When ``num_copy_streams <= 1``, falls back cleanly to a single thread-local stream (v1 behavior).
      - ``wait_many()`` synchronizes all posted shard streams in a single batch (polling with deadline or
        blocking ``cudaStreamSynchronize`` with full error checking on every stream).
    """

    def __init__(
        self,
        device: int = 0,
        create_context: bool = False,
        copy_streams: Optional[int] = None,
        blocking_sync: Optional[bool] = None,
    ):
        self.device = int(device)
        # A serving process imports with the GPU it already runs on. A context made here on another GPU would take
        # 0.57 GiB of a GPU that another process fills to its edge, so without one the importer refuses to start.
        if not create_context and not has_context(self.device):
            raise VmmError(
                f"this process has no CUDA context on device {self.device}; the NVLink transport does not create one"
            )
        self.num_copy_streams = resolve_copy_streams(copy_streams)
        if blocking_sync is None:
            blocking_sync = (
                os.environ.get("SGLANG_HICACHE_NVL3_BLOCKING_SYNC", "0") == "1"
            )
        self.blocking_sync = bool(blocking_sync)
        self.lib = cudart()
        self.tls = threading.local()
        self.attr = _Attr(
            1, _Loc(0, 0), _Loc(0, 0), 0
        )  # source read in stream order; no location hints
        self.attr_index = (ctypes.c_size_t * 1)(0)
        self.streams: List[ctypes.c_void_p] = []
        self.lock = threading.Lock()
        self.last_error = ""
        self._closed = False
        # Retain a ref to this device's primary CUDA context so worker threads can bind it via cuCtxSetCurrent
        # without ever creating a new context on another GPU. Released cleanly in close().
        d = drv()
        err, cu_dev = d.cuDeviceGet(self.device)
        _ok(d, err, f"cuDeviceGet({self.device})")
        self._cu_dev = cu_dev
        err, ctx = d.cuDevicePrimaryCtxRetain(cu_dev)
        _ok(d, err, f"cuDevicePrimaryCtxRetain(device {self.device})")
        self._primary_ctx = ctx

    def _ensure_ctx(self):
        """Ensure the importer's CUDA primary context and device are current on this thread."""
        if self._primary_ctx is not None:
            d = drv()
            err, cur = d.cuCtxGetCurrent()
            _ok(d, err, "cuCtxGetCurrent")
            if cur != self._primary_ctx:
                _ok(
                    d,
                    d.cuCtxSetCurrent(self._primary_ctx)[0],
                    f"cuCtxSetCurrent(device {self.device})",
                )
        if not getattr(self.tls, "device_bound", False):
            rc = self.lib.cudaSetDevice(self.device)
            if rc:
                raise VmmError(f"cudaSetDevice({self.device}): {_rt_err(rc)}")
            self.tls.device_bound = True

    def _stream_for(self, shard_idx: Optional[int] = None) -> ctypes.c_void_p:
        """Bind context on this thread and return the CUDA stream for ``shard_idx`` (slot 0 when single-stream)."""
        self._ensure_ctx()
        slot = (
            0
            if (self.num_copy_streams <= 1 or shard_idx is None)
            else (int(shard_idx) % self.num_copy_streams)
        )
        pool = getattr(self.tls, "stream_pool", None)
        if pool is None:
            pool = self.tls.stream_pool = {}
        s = pool.get(slot)
        if s is None:
            s = ctypes.c_void_p()
            rc = self.lib.cudaStreamCreateWithFlags(
                ctypes.byref(s), 1
            )  # cudaStreamNonBlocking
            if rc:
                raise VmmError(f"cudaStreamCreateWithFlags(slot={slot}): {_rt_err(rc)}")
            pool[slot] = s
            if slot == 0:
                self.tls.stream = s
            with self.lock:
                self.streams.append(s)
        return s

    def _thread(self):
        """Backward-compatible helper: bind device/context on this thread and return slot-0 stream."""
        return self._stream_for(0)

    def map(
        self,
        fabric: Sequence[bytes],
        chunks: Sequence[Tuple[int, int]],
        nbytes: int,
        granularity: int,
    ) -> Mapping:
        """Import the chunks' fabric handles, map them back to back, give this device access."""
        d = drv()
        self._thread()
        if len(fabric) != len(chunks):
            raise VmmError(f"{len(fabric)} fabric handles for {len(chunks)} chunks")
        t0 = time.monotonic()
        handles, addr = [], None
        try:
            for i, blob in enumerate(fabric):
                err, h = d.cuMemImportFromShareableHandle(
                    bytes(blob), d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                )
                _ok(
                    d,
                    err,
                    f"cuMemImportFromShareableHandle (chunk {i} of {len(fabric)})",
                )
                handles.append(h)
            err, a = d.cuMemAddressReserve(
                nbytes, max(granularity, HOST_GRANULARITY), 0, 0
            )
            _ok(d, err, f"cuMemAddressReserve of {nbytes} B")
            addr = int(a)
            for (off, n), h in zip(chunks, handles):
                _ok(
                    d,
                    d.cuMemMap(addr + off, n, 0, h, 0)[0],
                    f"cuMemMap at offset {off}",
                )
            acc = _access(
                d, d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, self.device
            )
            _ok(
                d,
                d.cuMemSetAccess(addr, nbytes, [acc], 1)[0],
                f"cuMemSetAccess (device {self.device})",
            )
        except BaseException:
            if addr is not None:
                d.cuMemUnmap(addr, nbytes)
                d.cuMemAddressFree(addr, nbytes)
            for h in handles:
                d.cuMemRelease(h)
            raise
        return Mapping(addr, nbytes, handles, list(chunks), time.monotonic() - t0)

    def unmap(self, m: Mapping) -> List[str]:
        """Unmap and release; returns the names of the calls' results (an importer of a dead owner must still get its
        address range back)."""
        d = drv()
        self._thread()
        out = [
            _name(d.cuMemUnmap(m.addr, m.nbytes)[0]),
            _name(d.cuMemAddressFree(m.addr, m.nbytes)[0]),
        ]
        out += sorted({_name(d.cuMemRelease(h)[0]) for h in m.handles})
        m.handles = []
        return out

    def post(
        self, dsts, srcs, sizes, shard_idx: Optional[int] = None
    ) -> ctypes.c_void_p:
        """One cudaMemcpyBatchAsync of len(sizes) copies (numpy uint64 arrays) on the shard's stream."""
        s = self._stream_for(shard_idx)
        rc = self.lib.cudaMemcpyBatchAsync(
            dsts.ctypes.data,
            srcs.ctypes.data,
            sizes.ctypes.data,
            int(sizes.size),
            ctypes.addressof(self.attr),
            ctypes.addressof(self.attr_index),
            1,
            s,
        )
        if rc:
            msg = _rt_err(rc)
            self.last_error = msg
            raise VmmError(
                f"cudaMemcpyBatchAsync of {int(sizes.size)} copies (shard={shard_idx}): {msg}"
            )
        return s

    def sync_stream(self, stream) -> str:
        """Blocking cudaStreamSynchronize with explicit error checking; returns DONE or ERR."""
        self._ensure_ctx()
        rc = self.lib.cudaStreamSynchronize(stream)
        if rc == 0:
            return "DONE"
        self.last_error = _rt_err(rc)
        return "ERR"

    def wait(self, stream, deadline: Optional[float] = None) -> str:
        """DONE | ERR | TIMEOUT for the copies posted on ``stream``."""
        if deadline is None or self.blocking_sync:
            return self.sync_stream(stream)
        self._ensure_ctx()
        spin_until = time.monotonic() + 0.002
        while True:
            rc = self.lib.cudaStreamQuery(stream)
            if rc == 0:
                return "DONE"
            if rc != CUDA_NOT_READY:
                self.last_error = _rt_err(rc)
                return "ERR"
            now = time.monotonic()
            if now >= deadline:
                return "TIMEOUT"
            if now >= spin_until:
                time.sleep(0.0001)

    def wait_many(
        self, streams_by_key: Dict[Any, Any], deadline: Optional[float] = None
    ) -> Dict[Any, str]:
        """Single batch synchronization over multiple concurrent shard streams.

        All shard copies are already in flight on their dedicated streams before this call.
        - In blocking mode (``blocking_sync=True`` or ``deadline is None``): calls ``cudaStreamSynchronize``
          on each active unique stream with full error checking (never leaves a stream unsynchronized).
        - In deadline mode: polls all pending unique streams together in one unified loop via ``cudaStreamQuery``
          and confirms completion, respecting ``deadline`` without serializing per-shard spins.
        """
        if not streams_by_key:
            return {}
        self._ensure_ctx()
        # Deduplicate streams in case multiple shards share a stream (e.g. copy_streams < num_shards or fallback 1)
        by_handle: Dict[int, Tuple[Any, List[Any]]] = {}
        for key, stream in streams_by_key.items():
            hid = stream.value if isinstance(stream, ctypes.c_void_p) else id(stream)
            entry = by_handle.get(hid)
            if entry is None:
                by_handle[hid] = (stream, [key])
            else:
                entry[1].append(key)

        results: Dict[Any, str] = {}
        if deadline is None or self.blocking_sync:
            for stream, keys in by_handle.values():
                rc = self.lib.cudaStreamSynchronize(stream)
                if rc == 0:
                    st = "DONE"
                else:
                    self.last_error = _rt_err(rc)
                    st = "ERR"
                for k in keys:
                    results[k] = st
            return results

        pending = list(by_handle.values())
        spin_until = time.monotonic() + 0.002
        while pending:
            still = []
            for stream, keys in pending:
                rc = self.lib.cudaStreamQuery(stream)
                if rc == 0:
                    # Finalize stream state cleanly via cudaStreamSynchronize (already complete -> immediate return)
                    sync_rc = self.lib.cudaStreamSynchronize(stream)
                    if sync_rc == 0:
                        st = "DONE"
                    else:
                        self.last_error = _rt_err(sync_rc)
                        st = "ERR"
                    for k in keys:
                        results[k] = st
                elif rc != CUDA_NOT_READY:
                    self.last_error = _rt_err(rc)
                    for k in keys:
                        results[k] = "ERR"
                else:
                    still.append((stream, keys))
            if not still:
                break
            pending = still
            now = time.monotonic()
            if now >= deadline:
                for _, keys in pending:
                    for k in keys:
                        results[k] = "TIMEOUT"
                break
            if now >= spin_until:
                time.sleep(0.0001)
        return results

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
            streams, self.streams = self.streams, []
        if streams:
            try:
                self._ensure_ctx()
            except Exception:
                pass
            for s in streams:
                rc = self.lib.cudaStreamDestroy(s)
                if rc:
                    self.last_error = _rt_err(rc)
        pool = getattr(self.tls, "stream_pool", None)
        if pool is not None:
            pool.clear()
        self.tls.stream = None
        self.tls.device_bound = False
        if self._primary_ctx is not None:
            ctx, self._primary_ctx = self._primary_ctx, None
            try:
                drv().cuDevicePrimaryCtxRelease(self._cu_dev)
            except Exception:
                pass
