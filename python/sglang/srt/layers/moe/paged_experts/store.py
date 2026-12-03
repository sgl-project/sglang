"""The host copy of every expert, the transfer of experts into GPU slots, and the loads that
fill it."""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import ctypes
import functools
import logging
import math
import mmap
import os
import sys
import threading
import weakref
from typing import (
    AbstractSet,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch

from sglang.srt.utils.device import (
    create_device_event,
    create_device_stream,
    device_stream_context,
)

logger = logging.getLogger(__name__)


def _pin_until_freed(shape, dtype: torch.dtype) -> torch.Tensor:
    """Page-locked host memory of exactly the tensor's size (torch's pinned allocator rounds
    every allocation up to a power of two): shared memory of that size, registered with CUDA
    in place, as multimodal_gen's layerwise offload does.

    The registration lasts as long as the storage, so as long as any tensor or view on it.
    When the storage is freed, the device first finishes its queued reads (page-in copies,
    gather), then the pages are unregistered, before torch releases them. Stores live as long
    as their model, so that sync happens only at exit or in tests.
    """
    nbytes = math.prod(shape) * dtype.itemsize
    fd = os.memfd_create("sglang-paged-experts", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, nbytes)
        storage = torch.UntypedStorage.from_file(
            f"/proc/self/fd/{fd}", shared=True, nbytes=nbytes
        )
    finally:
        os.close(fd)
    rc = int(torch.cuda.cudart().cudaHostRegister(storage.data_ptr(), nbytes, 0))
    if rc != 0:
        raise RuntimeError(
            f"Paged experts: cudaHostRegister of {nbytes} bytes failed (error {rc})"
        )
    weakref.finalize(storage, _unregister, storage.data_ptr())
    # On the CPU, as its storage, also under a default CUDA device (model construction).
    return torch.empty(0, dtype=dtype, device="cpu").set_(storage, 0, tuple(shape))


def _unregister(data_ptr: int) -> None:
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    rc = int(torch.cuda.cudart().cudaHostUnregister(data_ptr))
    if rc != 0:
        logger.warning("Paged experts: cudaHostUnregister failed (error %d)", rc)


def pinned_host(shape, dtype: torch.dtype) -> torch.Tensor:
    """Page-locked host memory for the current accelerator: exact-size registered shared
    memory (``_pin_until_freed``) on CUDA and ROCm; elsewhere the host allocator sglang's
    host KV pools use for that device (``ALLOC_MEMORY_FUNCS``)."""
    device = accelerator_type()
    if device in ("cuda", "hip"):
        return _pin_until_freed(shape, dtype)
    from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

    return ALLOC_MEMORY_FUNCS[device](
        dims=tuple(shape), dtype=dtype, device="cpu", pin_memory=True, allocator=None
    )


def accelerator_type() -> str:
    """The current accelerator's device type (cuda, also on ROCm; npu, xpu, ...)."""
    accelerator = getattr(torch, "accelerator", None)
    current = accelerator.current_accelerator() if accelerator is not None else None
    return current.type if current is not None else "cuda"


RowsLike = Dict[str, Tuple[Tuple[int, ...], torch.dtype]]


def rows_like(layer, names: Sequence[str]) -> RowsLike:
    """Each tensor's row shape and dtype, as the layer has it."""
    return {
        name: (tuple(getattr(layer, name).shape[1:]), getattr(layer, name).dtype)
        for name in names
    }


class HostExpertStore:
    """Holds all E experts of each paged tensor on the host, in the layer's GPU layout,
    page-locked. ``page_in`` is planned on the host; ``gather`` reads a plan on the GPU.

    The GPU tensors are looked up on the layer at every transfer, because a quantization
    method may rebind them after loading.
    """

    def __init__(self, rows: RowsLike, num_experts: int):
        self.host: Dict[str, torch.Tensor] = {
            name: self._alloc((num_experts, *shape), dtype)
            for name, (shape, dtype) in rows.items()
        }

    def _alloc(self, shape, dtype: torch.dtype) -> torch.Tensor:
        if math.prod(shape) == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        return pinned_host(shape, dtype)

    @contextlib.contextmanager
    def host_planned(self):
        """Around the planning and the waves of a host-planned step."""
        yield

    def in_host_rows(self) -> AbstractSet[int]:
        """The experts in host rows, for a store that reads the others from disk (inside
        ``host_planned``); empty for a store that holds every expert."""
        return frozenset()

    def page_in(self, layer, loads: Sequence[Tuple[int, int]]) -> None:
        """Copy each ``(expert, slot)`` pair's expert, of every paged tensor, into its slot."""
        for name, host in self.host.items():
            gpu = getattr(layer, name).data
            for expert, slot in loads:
                gpu[slot].copy_(host[expert], non_blocking=True)

    def bind_device_gather(self, layer) -> None:
        """Prepare ``gather``; called once the layer's tensors are final. The gather kernel
        reads the pinned store directly, through its UVA address."""
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_host_device_pointer,
        )

        hosts, gpus, sizes = [], [], []
        for name, host in self.host.items():
            gpu = getattr(layer, name).data
            row_bytes = host[0].numel() * host.element_size()
            if row_bytes == 0:
                continue  # e.g. GPTQ without act-order keeps empty g_idx tensors
            if not (gpu.is_contiguous() and row_bytes % 2 == 0):
                raise RuntimeError(
                    f"Paged experts: CUDA graphs need contiguous expert rows of an even "
                    f"size; {name} has {row_bytes} bytes per expert, "
                    f"contiguous={gpu.is_contiguous()}"
                )
            hosts.append(paged_experts_host_device_pointer(host))
            gpus.append(gpu.data_ptr())
            sizes.append(row_bytes)
        self._gather_args = [
            torch.tensor(v, dtype=torch.int64, device=gpu.device)
            for v in (hosts, gpus, sizes)
        ]

    def bind(self, layer, device_planned: bool) -> None:
        """Prepare the transfers once the layer's tensors are final; with
        ``device_planned``, steps are also decided on the GPU (``gather``)."""
        if device_planned:
            self.bind_device_gather(layer)

    def gather(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        count: torch.Tensor,
        blocks: int = 256,
    ) -> None:
        """Copy expert ``src[i]`` into GPU slot ``dst[i]`` for ``i < count[0]``, with every
        index read on the GPU (a device-planned step): capturable in a CUDA graph. ``blocks``:
        the copy's grid (narrow beside compute)."""
        from sglang.kernels.ops.moe.paged_experts import paged_experts_gather

        paged_experts_gather(*self._gather_args, src, dst, count, blocks=blocks)

    def resolve_pending(self) -> None:
        """Finish what the last ``gather`` left to the host."""


class PrefillStaging:
    """One scratch bank shared across the worker's eager prefill MoE waves."""

    def __init__(self, device, max_bytes: Optional[int] = None):
        self.device = torch.device(device)
        self.max_bytes = max_bytes
        self.stream = None
        self.buffer = None
        self.workspace_bytes = 0
        self.ready = create_device_event(self.device)
        self.consumed: list[torch.cuda.Event | None] = [None, None]

    def prepare(self, layer, host, num_slots, workspace_bytes=0):
        layout = {}
        offset = 0
        for name, tensor in host.items():
            shape = (num_slots, *tensor.shape[1:])
            if math.prod(shape) == 0:
                continue
            original = getattr(layer, name)
            stride = original.stride()
            # Keep the original runner layout, including any gaps between rows.
            elements = 1 + sum((size - 1) * step for size, step in zip(shape, stride))
            nbytes = elements * tensor.element_size()
            offset = (offset + 255) // 256 * 256
            layout[name] = (offset, nbytes, shape, stride, original)
            offset += nbytes
        if self.max_bytes is not None and offset > self.max_bytes:
            return None
        if self.stream is None:
            self.stream = create_device_stream(self.device)
        grow = self.buffer is None or self.buffer.numel() < offset
        if grow or workspace_bytes > self.workspace_bytes:
            if grow:
                self.buffer = None
            try:
                # Keep the runner's working memory live while admitting the
                # bank. This runs before any wave can overwrite A.
                workspace = (
                    torch.empty(workspace_bytes, device=self.device, dtype=torch.uint8)
                    if workspace_bytes
                    else None
                )
                if grow:
                    with device_stream_context(self.stream):
                        self.buffer = torch.empty(
                            offset, device=self.device, dtype=torch.uint8
                        )
                del workspace
            except torch.cuda.OutOfMemoryError:
                self.buffer = None
                self.workspace_bytes = 0
                return None
            self.workspace_bytes = workspace_bytes
        # Preserve the layer interface expected by each runner while leaving the real
        # parameters (including the addresses bound by decode) untouched.
        view = copy.copy(layer)
        view._parameters = layer._parameters.copy()
        view._buffers = layer._buffers.copy()
        for name, (start, size, shape, stride, original) in layout.items():
            tensor = self.buffer.narrow(0, start, size).view(original.dtype)
            tensor = tensor.as_strided(shape, stride)
            if isinstance(original, torch.nn.Parameter):
                tensor = torch.nn.Parameter(tensor, requires_grad=False)
            tensor.__dict__.update(original.__dict__)
            setattr(view, name, tensor)
        return view

    def stage(self, store, layer, loads, bank):
        with device_stream_context(self.stream):
            consumed = self.consumed[bank]
            if consumed is not None:
                self.stream.wait_event(consumed)
            if bank == 0:
                for name in store.host:
                    getattr(layer, name).record_stream(self.stream)
            store.page_in(layer, loads)
            self.ready.record(self.stream)

    @contextlib.contextmanager
    def consume(self, bank, staged):
        compute = torch.get_device_module(self.device).current_stream(self.device)
        if staged:
            compute.wait_event(self.ready)
        if bank == 1:
            self.buffer.record_stream(compute)
        try:
            yield
        finally:
            # The runner reads this bank directly, so its last GEMM must be queued
            # before the copy stream can reuse the same storage.
            consumed = self.consumed[bank]
            if consumed is None:
                consumed = create_device_event(self.device)
            consumed.record(compute)
            self.consumed[bank] = consumed


class ExpertLoads:
    """A layer's expert loads until the post-load step. A load waits (``defer``) as a write
    on a view of the mapped checkpoint, and ``rows`` replays a few experts' loads into K rows,
    so no table of all E experts is filled; a load that cannot wait (a stacked tensor, a
    copy) sends the waiting loads and every later one to ``table``, as without waiting."""

    def __init__(
        self,
        layer,
        names: Sequence[str],
        num_experts: int,
        num_slots: int,
        wait: bool = True,
    ):
        self.rows_like = rows_like(layer, names)
        self.num_experts = num_experts
        self.num_slots = num_slots
        # What a row holds where no load writes (e.g. padding a kernel adds), as on the GPU.
        self._created = {name: getattr(layer, name).data[:1].cpu() for name in names}
        self.waiting = wait
        # Experts whose checkpoint pages stay after a replay: a caller replays them again
        # soon and gives them back itself. Every other replayed expert's are given back.
        self.keep: Set[int] = set()
        self._writes: Dict[int, List[Tuple[str, Callable, torch.Tensor]]] = {}
        self._table: Optional[Dict[str, torch.Tensor]] = None
        self._buffer: Optional[Dict[str, torch.Tensor]] = None
        self._lock = threading.Lock()  # a model's loader may run in threads
        # Gives replayed pages back off the loading thread (``page_out``); ``drop`` ends it.
        self._pager: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def defer(
        self, expert: int, name: str, write: Callable, view: torch.Tensor
    ) -> bool:
        """Keep ``write`` (of ``name``'s row of ``expert`` into the one-row tensor it is
        given, reading ``view``) for later; False once the loads stopped waiting."""
        with self._lock:
            if not self.waiting:
                return False
            self._writes.setdefault(expert, []).append((name, write, view))
            return True

    @property
    def table(self) -> Dict[str, torch.Tensor]:
        """Every expert's rows; the waiting loads are written, and loads stop waiting."""
        with self._lock:  # a load in another thread waits until the rows are filled
            if self._table is None:
                self._table = {
                    name: c.expand(self.num_experts, *c.shape[1:]).clone()
                    for name, c in self._created.items()
                }
                writes, self._writes, self.waiting = self._writes, {}, False
                for expert, items in writes.items():
                    for name, write, _ in items:
                        write(self._table[name][expert : expert + 1])
        return self._table

    def rows(
        self,
        experts: Sequence[int],
        out: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Each tensor's rows of ``experts`` (at most K; repeats allowed), in ``out`` or in a
        buffer the next call reuses; their checkpoint pages are then given back, unless
        ``keep`` holds them."""
        if out is None:
            if self._buffer is None:
                self._buffer = {
                    name: torch.empty((self.num_slots, *shape), dtype=dtype)
                    for name, (shape, dtype) in self.rows_like.items()
                }
            out = {name: b[: len(experts)] for name, b in self._buffer.items()}
        if self._table is not None:
            for name, r in out.items():
                r.copy_(self._table[name][list(experts)])
            return out
        first = {}
        for i, expert in enumerate(experts):
            if expert in first:  # a repeat (padding): copy the row written already
                for r in out.values():
                    r[i].copy_(r[first[expert]])
                continue
            first[expert] = i
            for name, r in out.items():
                r[i].copy_(self._created[name][0])
            for name, write, _ in self._writes.get(expert, ()):
                write(out[name][i : i + 1])
        self.page_out(e for e in first if e not in self.keep)
        return out

    def read_ahead(self, experts: Iterable[int]) -> None:
        """Read the checkpoint pages of ``experts``' waiting loads ahead
        (``MADV_WILLNEED``)."""
        self._advise(experts, _MADV_WILLNEED)

    def page_out(self, experts: Iterable[int]) -> None:
        """Give the checkpoint pages of ``experts``' waiting loads back (``MADV_PAGEOUT``), once
        replayed, so that they push no other memory to swap. The kernel reclaims them
        synchronously, so this runs on a thread of its own, next to the next chunk's replay."""
        views = [v for e in experts for _, _, v in self._writes.get(e, ())]
        if not views or _MADV_PAGEOUT is None:
            return
        if self._pager is None:
            self._pager = concurrent.futures.ThreadPoolExecutor(
                1, thread_name_prefix="paged-experts-pageout"
            )
        self._pager.submit(_madvise_all, views, _MADV_PAGEOUT)

    def _advise(self, experts: Iterable[int], advice: Optional[int]) -> None:
        _madvise_all(
            [v for e in experts for _, _, v in self._writes.get(e, ())], advice
        )

    def drop(self) -> None:
        """Release the loads and the checkpoint views they hold, once the pages handed to
        ``page_out`` are given back."""
        if self._pager is not None:
            pager, self._pager = self._pager, None
            pager.shutdown(wait=True)
        with self._lock:
            self._writes, self._table, self._buffer = {}, None, None
            self.waiting = False
            self.keep = set()


# Linux's values; Python's mmap module exports MADV_PAGEOUT only where it was built with it.
_LINUX = sys.platform.startswith("linux")
_MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", None)
_MADV_PAGEOUT = getattr(mmap, "MADV_PAGEOUT", 21 if _LINUX else None)


@functools.lru_cache(maxsize=None)
def _libc():
    """The C library's ``madvise``, loaded on first use; None where there is none."""
    if not _LINUX:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    except (OSError, AttributeError):
        return None
    return libc


def _madvise_all(views: Sequence[torch.Tensor], advice: Optional[int]) -> None:
    for view in views:
        _madvise(view, advice)


def _madvise(view: torch.Tensor, advice: Optional[int]) -> None:
    """``madvise`` the pages a tensor (a view of a mapped file) spans. Advice the kernel does
    not know (``MADV_PAGEOUT`` before Linux 5.4) is ignored: never ``MADV_DONTNEED``, which
    would zero memory that is not backed by a file."""
    nbytes = view.numel() * view.element_size()
    libc = _libc()
    if not nbytes or advice is None or libc is None:
        return
    start = view.data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE
    length = view.data_ptr() + nbytes - start
    libc.madvise(start, length, advice)


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal as bytes: NaN equals itself and -0.0 differs from 0.0, unlike ``torch.equal``."""
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
    )
