"""Locality domains (dies) of sm_107a for the grouped GEMMs of short batches.

A Rubin GPU has two dies, each with its own memory. An SM reads its own die's memory at about twice the bandwidth of the
other die's (one die's SMs streaming: 8.0-8.2 TB/s from their own memory, 3.9 TB/s from the other's; both dies at once,
each from its own memory: 14.6 TB/s, against 12.3 TB/s from ordinary allocations, which interleave both dies' memory at
a fine grain). The short batches' weight-major GEMMs are bound by the weights' DRAM traffic, so they run faster when
every SM reads weights from its own die (``schedule_sm107.die_schedule``):

- ``localize_weights``: the weights in the split layout ``[2, E, N / 2, ...]`` (each expert's first N / 2 rows, then
  the second halves of all experts; with their block scales), the first half in die 0's memory and the second in die
  1's, in one virtual address range (``split_empty``). Every path reads this layout (a 128-row weight tile's index is
  remapped, ``split_tile``), so a localized weight set is the only copy. Its memory is released by
  ``release_deferred`` once its tensors are gone (by the next ``split_empty`` or weight preparation on its device, or
  an explicit call outside any CUDA graph capture), not by their finalizers;
- ``sm_table``: the die of each SM, probed once per device by the latency of dependent loads from each die's memory
  after an L2 flush (one CTA per SM; its own die's memory answers in about 0.65x the time of the other's). The kernels take it as
  compile-time constants (``SmTable.mask``).

Without two locality domains (other GPUs, or an SM table that cannot be probed) the weights keep their ordinary layout
and nothing here is used. The die only orders the GEMMs' tiles: the output bits do not depend on it.
"""

import collections
import contextlib
import warnings
import weakref
from typing import NamedTuple, Optional

import torch

ARCH = (10, 7)  # sm_107a
DOMAINS = 2
SM_IDS = 256  # SM ids covered by SmTable.mask
PROBE_HOPS = 48  # dependent loads per die and SM
PROBE_SLOT = 65536  # bytes between the chain's loads
PROBE_SLOTS = 512  # slots per die buffer (32 MiB)
PROBE_ATTEMPTS = 3
PROBE_MIN_RATIO = (
    1.2  # the other die's latency over the own die's, at least, for every SM
)


def _cu():
    from cuda.bindings import driver

    return driver


def _ok(result):
    """The value of a cuda-python driver call, raising RuntimeError on an error."""
    err = result[0] if isinstance(result, tuple) else result
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver error {err}")
    if isinstance(result, tuple):
        return result[1] if len(result) == 2 else result[1:]
    return None


def _index(device) -> int:
    d = torch.device(device) if device is not None else torch.device("cuda")
    return d.index if d.index is not None else torch.cuda.current_device()


def domain_count(device=None) -> int:
    """The number of locality domains of ``device`` (``CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT``): 2 on Rubin, 1
    when the device, driver or cuda-python does not expose them."""
    try:
        cu = _cu()
        attr = getattr(
            cu.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT", None
        )
        if attr is None:
            return 1
        dev = _ok(cu.cuDeviceGet(_index(device)))
        return max(1, int(_ok(cu.cuDeviceGetAttribute(attr, dev))))
    except Exception:  # noqa: BLE001 - no driver support: one domain
        return 1


def supported(device=None) -> bool:
    """Whether ``device`` is an sm_107a GPU with two locality domains."""
    try:
        idx = _index(device)
        return (
            torch.cuda.get_device_capability(idx) == ARCH
            and domain_count(idx) == DOMAINS
        )
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------- domain memory


def pointer_domain(ptr: int) -> int:
    """The locality domain of the memory at address ``ptr`` (``CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL``): -1 for
    memory not homed on one domain (ordinary allocations), or when the attribute cannot be read."""
    try:
        cu = _cu()
        attr = cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL
        return int(_ok(cu.cuPointerGetAttribute(attr, int(ptr))))
    except Exception:  # noqa: BLE001
        return -1


class _Pending:
    """A mapping to release, in steps: a device synchronize (``sync``: kernels may still read it) and the unmaps
    (``ranges``, by default the whole address range), its physical allocations (``handles``), then its address range
    (``reserved``); each step is removed once done. A step that raises leaves the remaining ones for a later attempt.
    ``split_empty`` undoes a failed allocation through one too (``ranges``: the parts it mapped; no synchronize)."""

    __slots__ = ("device_index", "va", "size", "sync", "ranges", "handles", "reserved")

    def __init__(
        self, device_index, va, size, handles, ranges=None, reserved=True, sync=True
    ):
        self.device_index, self.va, self.size = device_index, va, size
        self.sync, self.reserved = sync, reserved
        self.ranges = [(va, size)] if ranges is None else list(ranges)
        self.handles = list(handles)

    def release(self):
        cu = _cu()
        if self.ranges and self.sync:
            torch.cuda.synchronize(self.device_index)
        while self.ranges:
            _ok(cu.cuMemUnmap(*self.ranges[0]))
            self.ranges.pop(0)
        while self.handles:
            _ok(cu.cuMemRelease(self.handles[0]))
            self.handles.pop(0)
        if self.reserved:
            _ok(cu.cuMemAddressFree(self.va, self.size))
            self.reserved = False


# _Pending mappings whose tensors are gone, released by release_deferred. No lock: a finalizer can run on a thread in
# the middle of the queue's own operations (a garbage collection at any bytecode), so _free only appends and
# release_deferred only pops from the left, each atomic.
_DEFERRED: collections.deque = collections.deque()


def _capturing(device_index) -> bool:
    """Whether the current stream of device ``device_index`` is capturing a CUDA graph."""
    with torch.cuda.device(device_index):
        return torch.cuda.is_current_stream_capturing()


def release_deferred(device=None):
    """Release the locality-domain memory whose tensors are gone (queued by their finalizers, ``_free``) on ``device``
    (None: every device): a device synchronize, then the unmap and the frees. Call it where no CUDA graph capture is
    underway on that device (every device with queued memory, for None), on any stream or thread: a device synchronize
    while any of its streams captures breaks that capture, and only the current stream's capture state can be queried
    (a mapping whose device's current stream captures stays queued). ``split_empty`` (``localize_weights``,
    ``sm_table``) and ``weights.prepare_view`` call it for their device first, as they already need a point without a
    capture there; otherwise the memory of freed localized weights stays mapped until this is called. A mapping whose
    release fails goes back to the queue with its remaining steps (then a warning), and the others are still released;
    never raises."""
    idx = None if device is None else _index(device)
    todo: list = []
    keep: list = []
    errors, done = [], 0
    try:
        # what is queued now; a mapping queued meanwhile (on another thread, or by a finalizer on this one) waits
        with contextlib.suppress(IndexError):  # (another thread took the rest)
            for _ in range(len(_DEFERRED)):
                todo.append(_DEFERRED.popleft())
        for p in todo:
            try:
                if (idx is not None and p.device_index != idx) or _capturing(
                    p.device_index
                ):
                    keep.append(p)
                else:
                    p.release()
            except Exception as exc:  # noqa: BLE001 - kept for a retry; the other mappings are released
                keep.append(p)
                errors.append(exc)
            done += 1
    finally:
        # the mappings not reached (an interrupt) stay queued too
        keep += [p for p in todo[done:] if p not in keep]
        _DEFERRED.extend(keep)
    for err in errors:
        # after the requeue; a warning filter that raises (warnings as errors) does not escape
        with contextlib.suppress(Exception):
            warnings.warn(
                f"firefly: releasing locality-domain memory failed, kept for a retry: {err}",
                stacklevel=2,
            )


def _free(device_index, va, size, handles):
    """Finalizer of a mapping (its tensors are gone): queued for ``release_deferred``. Not released here: a finalizer
    runs wherever the last tensor dies, possibly while another stream or thread captures a CUDA graph, which the
    release's device synchronize would break."""
    _DEFERRED.append(_Pending(device_index, va, size, handles))


class _Mapping:
    """The owner of a mapping: ``torch.as_tensor`` keeps it while any tensor over the memory lives; then its finalizer
    queues the mapping for ``release_deferred`` (``_free``)."""

    def __init__(self, ptr, nbytes, device_index, va, size, handles):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }
        weakref.finalize(self, _free, device_index, va, size, handles)


def _granularity(device_index) -> int:
    cu = _cu()
    return int(
        _ok(
            cu.cuMemGetAllocationGranularity(
                _prop(device_index, 0),
                cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        )
    )


def _prop(device_index, domain):
    cu = _cu()
    p = cu.CUmemAllocationProp()
    p.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    p.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    if hasattr(p.location, "localized"):
        p.location.localized.deviceId = device_index
        p.location.localized.localityDomainId = domain
    else:
        # Compatibility shim for cuda-bindings 13.4 builds (e.g. sglang 20261107
        # image) that expose CUmemLocation.id instead of the .localized union:
        # bit-packed as device_index | (domain << 8), verified on VR200 SM107.
        p.location.id = int(device_index) | (int(domain) << 8)
    return p


def split_empty(first: int, second: int, device=None) -> Optional[torch.Tensor]:
    """An uninitialized uint8 tensor of ``first + second`` bytes whose bytes [0, first) are in die 0's memory and
    [first, first + second) in die 1's (``second`` 0: all in die 0; ``first`` 0: all in die 1), or None where that
    cannot be allocated or the placement reads back otherwise (``pointer_domain``). One virtual address range: the data
    starts ``(-first) mod granularity`` bytes into it, so that the cut falls on a page boundary and no byte is on the
    wrong die (at most two pages of padding). Driver memory, not PyTorch's caching allocator: once the last tensor over
    it is freed, queued for ``release_deferred`` (called first here for this device, or by the caller). A failed
    allocation is undone; a step of that which fails is queued for ``release_deferred`` with the ones after it."""
    cu = _cu()
    idx = _index(device)
    handles: list = []
    mapped: list = []
    va = 0
    size = 0
    try:
        release_deferred(idx)
        g = _granularity(idx)
        off = (-first) % g if first and second else 0
        size = -(-(off + first + second) // g) * g
        cut = off + first  # a multiple of g when both parts are present
        parts = [(0, cut, 0), (cut, size - cut, 1)] if first and second else []
        if not parts:
            parts = [(0, size, 0 if first else 1)]
        va = int(_ok(cu.cuMemAddressReserve(size, 0, 0, 0)))
        for start, n, dom in parts:
            h = _ok(cu.cuMemCreate(n, _prop(idx, dom), 0))
            handles.append(h)
            _ok(cu.cuMemMap(va + start, n, 0, h, 0))
            mapped.append((va + start, n))
        acc = cu.CUmemAccessDesc()
        acc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        acc.location.id = idx
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ok(cu.cuMemSetAccess(va, size, [acc], 1))
        ptr = va + off
        checks = [(ptr, 0), (ptr + first - 1, 0)] if first else []
        checks += [(ptr + first, 1), (ptr + first + second - 1, 1)] if second else []
        if any(pointer_domain(p) != d for p, d in checks):
            raise RuntimeError("placement")
    except Exception:  # noqa: BLE001 - no locality-domain memory: the caller keeps the ordinary layout
        # undone in steps (nothing has used the memory: no synchronize); what fails is left for release_deferred
        undo = _Pending(idx, va, size, handles, mapped, reserved=bool(va), sync=False)
        try:
            undo.release()
        except Exception:  # noqa: BLE001
            _DEFERRED.append(undo)
        return None
    owner = _Mapping(ptr, first + second, idx, va, size, handles)
    return torch.as_tensor(owner, device=torch.device("cuda", idx))


def is_split(t: torch.Tensor) -> bool:
    """Whether ``t`` (a ``localize_tensor`` result) has its first half in die 0's memory and its second in die 1's."""
    n = t.numel() * t.element_size()
    if t.dim() != 4 or n == 0 or n % 2:
        return False
    p = t.data_ptr()
    return (
        pointer_domain(p) == 0
        and pointer_domain(p + n // 2 - 1) == 0
        and pointer_domain(p + n // 2) == 1
        and pointer_domain(p + n - 1) == 1
    )


# ------------------------------------------------------------------------------------------- SM table


class SmTable(NamedTuple):
    """The die of each SM of a device: ``mask[i]`` bit b set when SM ``32 i + b`` is on die 1; ``counts``: the SMs of
    die 0 and die 1."""

    mask: tuple
    counts: tuple

    def die(self, sm: int) -> int:
        return (self.mask[sm // 32] >> (sm % 32)) & 1


_TABLES: dict = {}


def sm_table(device=None) -> Optional[SmTable]:
    """The ``SmTable`` of ``device``, probed once per process and device; None where it is not a two-domain sm_107a GPU,
    while the device's current stream captures a CUDA graph (nothing is cached then), or where the probe does not
    classify every SM (``PROBE_ATTEMPTS``, ``PROBE_MIN_RATIO``)."""
    idx = _index(device)
    if idx in _TABLES:
        return _TABLES[idx]
    if not supported(idx):
        _TABLES[idx] = None
        return None
    if _capturing(idx):  # (the probe synchronizes device idx)
        return None
    table = None
    try:
        with torch.cuda.device(idx):
            table = _probe(idx)
    except Exception:  # noqa: BLE001 - no table: the ordinary schedule
        table = None
    _TABLES[idx] = table
    return table


def _chain(buf: torch.Tensor):
    """Fill ``buf`` (``PROBE_SLOTS`` slots of ``PROBE_SLOT`` bytes) with the chase: every 8-byte word of slot s holds
    the address of the same word in slot (s + 97) % PROBE_SLOTS."""
    words = PROBE_SLOT // 8
    s = torch.arange(PROBE_SLOTS, device=buf.device, dtype=torch.int64)
    nxt = (s + 97) % PROBE_SLOTS
    w = torch.arange(words, device=buf.device, dtype=torch.int64) * 8
    v = buf.data_ptr() + (nxt * PROBE_SLOT).view(-1, 1) + w.view(1, -1)
    buf.view(torch.int64).copy_(v.view(-1))


def _probe(idx) -> Optional[SmTable]:
    from .probe import probe_latency

    nbytes = PROBE_SLOT * PROBE_SLOTS
    bufs = [split_empty(nbytes, 0, idx), split_empty(0, nbytes, idx)]
    if any(b is None for b in bufs):
        return None
    for b in bufs:
        _chain(b)
    props = torch.cuda.get_device_properties(idx)
    sms = props.multi_processor_count
    # the chains' lines must come from memory: the L2 keeps lines of the other die too (written lines read back in
    # about the same time from either die), so every attempt first writes twice the L2's size elsewhere
    half = max(props.L2_cache_size, 64 << 20)
    flush = split_empty(half, half, idx)
    if flush is None:
        return None
    seen: dict = {}
    for i in range(PROBE_ATTEMPTS):
        flush.fill_(i)
        rows = probe_latency(bufs[0], bufs[1], sms, PROBE_HOPS, PROBE_SLOT)
        for sm, t0, t1 in rows:
            seen.setdefault(sm, []).append((t0, t1))
        if len(seen) >= sms:
            break
    if len(seen) != sms or max(seen) >= SM_IDS:
        return None
    mask = [0] * (SM_IDS // 32)
    counts = [0, 0]
    for sm, ts in seen.items():
        t0 = sorted(t[0] for t in ts)[len(ts) // 2]
        t1 = sorted(t[1] for t in ts)[len(ts) // 2]
        if max(t0, t1) < PROBE_MIN_RATIO * min(t0, t1):
            return None
        d = int(t1 < t0)
        counts[d] += 1
        mask[sm // 32] |= d << (sm % 32)
    if min(counts) == 0:
        return None
    return SmTable(tuple(mask), tuple(counts))


# ------------------------------------------------------------------------------------------- split layout


def split_ok(t: torch.Tensor) -> bool:
    """Whether a weight or block-scale tensor ``[E, N, X]`` can take the split layout: N a multiple of 512, so that each
    half holds whole 256-row tiles (the CTA pairs' weight tiles)."""
    return t.dim() == 3 and t.shape[1] % 512 == 0


def localize_tensor(t: torch.Tensor) -> Optional[torch.Tensor]:
    """``t`` ``[E, N, X]`` in the split layout ``[2, E, N / 2, X]``, the first half in die 0's memory and the second in
    die 1's (``split_empty``); None where ``split_ok`` or the allocation fails. A block-scale tensor ``[E, N, K / 16]``
    in the 128x4 layout takes the same layout: its 128-row blocks are contiguous."""
    if not split_ok(t):
        return None
    t = t.contiguous()
    e, n, x = t.shape
    nbytes = t.numel() * t.element_size()
    buf = split_empty(nbytes // 2, nbytes // 2, t.device)
    if buf is None:
        return None
    out = buf.view(t.dtype).view(2, e, n // 2, x)
    out.copy_(t.view(e, 2, n // 2, x).transpose(0, 1))
    return out


def split_tile(w, nt: int, e: int):
    """Weight tile ``w`` (of tiles of 128 or 256 rows, ``nt`` per expert, ``e`` experts) of the ordinary layout -> its
    tile in the split layout: expert x, tile n -> (n // (nt / 2)) * e * nt / 2 + x * nt / 2 + n % (nt / 2). Plain
    integers or DSL values."""
    h = nt // 2
    x = w // nt
    n = w % nt
    return ((n // h) * e + x) * h + n % h
