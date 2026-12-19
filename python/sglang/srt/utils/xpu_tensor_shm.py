"""Host shared-memory staging for XPU tensors crossing a process boundary.

PyTorch has no XPU tensor IPC: ``UntypedStorage`` exposes ``_share_cuda_`` but no
``_share_xpu_``, and ``torch.multiprocessing.reductions.reduce_tensor`` has no XPU
branch, so pickling an XPU tensor with ``ForkingPickler`` falls through to the CPU
storage path and dies with ``RuntimeError: _share_fd_: only available on CPU``.
Under Ray the fd fallback instead fails as
``AuthenticationError: digest received was wrong``, because fd passing needs a
shared authkey that a trainer actor and an mp.spawn-ed scheduler never share.

The fallback stages the bytes through a POSIX shared-memory segment: the producer
copies device -> host SHM, the payload carries only the segment name, and the
consumer maps it and copies host -> its own XPU device. The transfer is a copy,
so the rebuilt tensor is contiguous and aliases nothing.

Each engine rank reads only its own payload, at tp_size * pp_rank + tp_rank, so
a payload has one reader. Who unlinks its segments depends on whether the
producer can tell that reader is done:

  * With one pipeline stage, ``Engine.update_weights_from_tensor`` returns only
    after the whole TP group has loaded -- the replying rank waits on a TP
    barrier -- so inside ``staged_xpu_segments(producer_owned=True)`` the
    producer owns the segments: the copies ``serialize_per_reader`` makes of
    one payload, one per rank, share each tensor's segment, and leaving the
    block unlinks exactly what it staged, whether or not anyone read it.
  * Otherwise the reader unlinks it, after reading it, after turning the
    request down unread (release_unread) or after a read that stopped partway,
    and the tokenizer does for a request it turns down before dispatch, which
    reaches no reader. Stage 0 replies for
    the engine while later stages may still be loading, so the producer cannot
    tell. LoRA loads take this path at every pipeline size, so their staging
    does not depend on when the handler replies. This also covers producers
    that hand a payload off and return (``weight_sync.utils.update_weights`` on
    its non-root ranks); a crash between staging and loading leaves such a
    payload's segment in /dev/shm.

Inside a ``staged_xpu_segments`` block, an exception before ``hand_off()`` --
serialization running out of /dev/shm partway, say -- unlinks everything the
block staged, in either mode, because no reader can have the payloads. One after
it unlinks nothing, because a reader may still be mapping them: a producer's own
segments are then reclaimed by its resource_tracker at exit, and the others are
left to their readers.

TODO(siju-samuel): drop this module once ``reduce_tensor`` routes XPU tensors
(https://github.com/intel/torch-xpu-ops/issues/1678).
"""

import contextlib
import contextvars
import io
import logging
import mmap
import os
import re
import sys
import threading
from multiprocessing import resource_tracker, shared_memory
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch.multiprocessing import reductions

from sglang.srt.utils.device import is_xpu
from sglang.srt.utils.serialization import (
    MultiprocessingSerializer,
    SafeUnpickler,
    normalize_serialized_named_tensor_payload,
)
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

if os.name == "posix":
    import _posixshmem  # what shared_memory itself maps and unlinks segments with

logger = logging.getLogger(__name__)

_is_xpu = is_xpu()

_SEGMENT_KIND = "xputensor"
# make_shm_name("xputensor") -> sgl_shm_xputensor_<pid>_<8 hex>
_SEGMENT_NAME = re.compile(rf"sgl_shm_{_SEGMENT_KIND}_\d+_[0-9a-f]{{8}}")

# Held by every installer of a torch.multiprocessing reducer, across its guard,
# the original it saves and the registration: two threads installing at once
# could otherwise save one patch as the other's original, so that non-XPU
# reductions recurse, or return before the reducer is registered. Reentrant,
# because monkey_patch_torch_reductions installs the XPU one while holding it.
reduction_patch_lock = threading.RLock()


class StagedXpuSegments:
    """The segments one ``staged_xpu_segments`` block staged."""

    def __init__(self, producer_owned: bool):
        self.producer_owned = producer_owned
        # Every segment the block staged, in either mode, for an exception
        # before hand_off() to unlink.
        self._names: List[str] = []
        # Producer-owned, inside serialize_per_reader only: source key ->
        # (segment name, source tensor). Holding the tensor keeps its storage
        # address from being reused, and nothing can write it between the
        # copies, which is what makes the address a sound key. A version
        # counter would not do: a write through .data, or through an alias with
        # its own counter, leaves it unchanged.
        self._by_source: Dict[tuple, Tuple[str, torch.Tensor]] = {}
        self._sharing = False
        self._handed_off = False

    def hand_off(self) -> None:
        """Mark the payloads as on their way to their readers.

        Call it right before sending the request that carries them. From here
        an exception unlinks nothing, because a reader may already be mapping
        them; before it, an exception unlinks everything the block staged.
        """
        self._handed_off = True

    def _stage(self, tensor: torch.Tensor) -> str:
        if not (self.producer_owned and self._sharing):
            name = _stage_to_shm(
                tensor.detach().contiguous(), producer_owned=self.producer_owned
            )
            self._names.append(name)
            return name
        key = _source_key(tensor)
        if key not in self._by_source:
            name = _stage_to_shm(tensor.detach().contiguous(), producer_owned=True)
            self._names.append(name)
            self._by_source[key] = (name, tensor)
        return self._by_source[key][0]

    def _close(self, failed: bool) -> None:
        try:
            self._unlink_staged(failed)
        finally:
            # The handle outlives the block in `with ... as staging`, so let go
            # of the source tensors -- a whole device bucket -- here.
            self._by_source.clear()
            self._names.clear()

    def _unlink_staged(self, failed: bool) -> None:
        if failed and self._handed_off:
            if self._names:
                logger.warning(
                    "A request failed after its payloads were sent; leaving its %d "
                    "staged XPU tensor segment(s) to %s, as a reader may still be "
                    "mapping them.",
                    len(self._names),
                    (
                        "this process' resource_tracker, which unlinks them at exit"
                        if self.producer_owned
                        else "their readers"
                    ),
                )
            return
        if self.producer_owned:
            for name in self._names:
                _unlink_by_name(name)
        elif failed:
            for name in self._names:
                _unlink_untracked(name)


# The innermost open staged_xpu_segments block.
_scope: contextvars.ContextVar[Optional[StagedXpuSegments]] = contextvars.ContextVar(
    "xpu_tensor_shm_scope", default=None
)


def monkey_patch_xpu_tensor_reductions() -> None:
    """Make ForkingPickler stage XPU tensors through host SHM. Idempotent and
    thread safe."""
    if not _is_xpu or os.name != "posix":
        return
    with reduction_patch_lock:
        if hasattr(reductions, "_reduce_tensor_before_xpu_patch"):
            return
        reductions._reduce_tensor_before_xpu_patch = reductions.reduce_tensor
        reductions.reduce_tensor = _reduce_tensor_maybe_xpu
        reductions.init_reductions()
    logger.info(
        "XPU has no GPU tensor IPC: serialized XPU tensors are staged through "
        "host shared memory."
    )


@contextlib.contextmanager
def staged_xpu_segments(producer_owned: bool) -> Iterator[StagedXpuSegments]:
    """Decide who unlinks the shared memory behind XPU tensors serialized in the
    block.

    Wrap both the serialization and the request that carries the payloads, and
    call ``hand_off()`` on the yielded handle right before sending it: an
    exception before that unlinks everything the block staged, and one after it
    nothing. Pass ``producer_owned=True`` only if that request returns after
    every reader is done -- one pipeline stage, and a handler whose replying rank
    waits on a TP barrier first, as update_weights_from_tensor's does. The block
    then unlinks the segments on a normal exit, no reader unlinks them, and the
    copies ``serialize_per_reader`` makes share each tensor's segment; every
    other serialization stages afresh. Otherwise each payload's reader unlinks
    it: later pipeline stages, or the other TP ranks of a handler with no such
    barrier, may still be reading when the request returns. Scopes nest; the
    innermost one decides. A no-op off XPU.
    """
    monkey_patch_xpu_tensor_reductions()
    staging = StagedXpuSegments(producer_owned)
    token = _scope.set(staging)
    failed = True
    try:
        yield staging
        failed = False
    finally:
        _scope.reset(token)
        staging._close(failed)


def serialize_per_reader(obj: Any, readers: int, output_str: bool = False) -> list:
    """``readers`` serializations of ``obj``, one per reader, back to back.

    In a producer-owned block they share each XPU tensor's segment, so one host
    copy serves every reader: nothing can write the tensors between the copies.
    Anywhere else this is just the loop, as CUDA needs it -- each reader's own
    serialization keeps producer-side CUDA-IPC refcounts right.
    """
    staging = _scope.get()
    if staging is not None:
        staging._sharing = True
    try:
        return [
            MultiprocessingSerializer.serialize(obj, output_str=output_str)
            for _ in range(readers)
        ]
    finally:
        if staging is not None:
            staging._sharing = False
            # Later serializations stage afresh, whatever was written meanwhile.
            staging._by_source.clear()


def shared_reader_segments(
    payloads: Any, nested: Optional[Callable[[Any, int], list]] = None
) -> List[str]:
    """Segments the readers of ``payloads`` would rebuild more than once, where
    the reader unlinks them.

    Such a segment can be rebuilt only once: the first rebuild unlinks it, and
    every later one finds it gone. A sender repeating one payload for several
    readers -- ``[payload] * n`` outside a producer-owned block -- produces them.
    Reader ``i`` reads ``payloads[i]`` and, if ``nested`` is given, each payload
    ``nested(unpickled, i)`` picks out of it, with every tensor and storage of
    ``unpickled`` a placeholder: a repeated outer payload is then fine as long
    as each reader's nested payload is its own. Every rebuild counts, a reader's
    own included -- one nested payload picked twice is read twice -- while a
    tensor pickled twice within one payload is rebuilt once and listed once.
    Empty off XPU; a payload that cannot be scanned is skipped, for its own
    reader to turn down.
    """
    if not _is_xpu or not isinstance(payloads, (list, tuple)):
        return []
    seen, shared = set(), set()
    for reader, payload in enumerate(payloads):
        names, unpickled = _reader_owned_segments(payload)
        if nested is not None and unpickled is not None:
            for inner in nested(unpickled, reader):
                names += _reader_owned_segments(inner)[0]
        for name in names:
            (shared if name in seen else seen).add(name)
    return sorted(shared)


def _reader_owned_segments(payload: Any) -> Tuple[List[str], Any]:
    """The segments of ``payload`` its reader unlinks, and the payload unpickled
    with placeholders; ([], None) if it cannot be scanned."""
    try:
        unpickler = _ScanUnpickler(
            io.BytesIO(normalize_serialized_named_tensor_payload(payload))
        )
        unpickled = unpickler.load()
    except Exception:
        return [], None
    return unpickler.reader_owned, unpickled


def release_unread(payload: Any) -> Optional[Any]:
    """Unlink the segments of a payload its one reader turns down unread.

    A segment its reader unlinks goes away only when that reader rebuilds it, so
    whoever turns a request down before its reader deserializes it -- the
    tokenizer before dispatch, or a rank with no weight-update session open, a
    selected runner refusing the write, or none of the selected runners on its
    stage -- must release the payload, or each such rejection leaks a host copy
    of the bucket.
    Only the staged XPU tensors are acted on. Every other tensor or storage in
    the payload -- a CPU tensor's fd, a CUDA IPC handle -- is left unopened, so a
    rebuild that would fail, as fd passing does between processes with different
    authkeys, cannot stop the release before it reaches them.
    Returns the payload with every tensor and storage as a placeholder, for the
    caller to release any per-rank payloads nested in it, or None off XPU.
    Best effort: the caller is already answering with an error, so a failure
    here is logged rather than raised.
    """
    if not _is_xpu:
        return None
    try:
        data = normalize_serialized_named_tensor_payload(payload)
        return _ReleaseUnpickler(io.BytesIO(data)).load()
    except Exception:
        logger.warning("Failed to release an unread XPU tensor payload", exc_info=True)
        return None


class _Unread:
    """Stands in for a tensor or storage a release leaves unopened.

    It takes any arguments and any state, so whatever the payload builds around
    it still unpickles.
    """

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Unread()


# Modules whose allowlisted globals rebuild a tensor or a storage -- receive an
# fd, open an IPC handle -- or wrap one.
_REBUILD_MODULES = frozenset(
    {
        "multiprocessing.reduction",
        "multiprocessing.resource_sharer",
        "sglang.srt.utils.patch_torch",
        "torch._tensor",
        "torch._utils",
        "torch.multiprocessing.reductions",
        "torch_mlu.mlu.reductions",
        "torch_npu.multiprocessing.reductions",
    }
)


class _ReleaseUnpickler(SafeUnpickler):
    """Unpickle a payload only as far as releasing it needs."""

    def find_class(self, module, name):
        if (module, name) == (
            "sglang.srt.utils.xpu_tensor_shm",
            "_rebuild_xpu_tensor_from_shm",
        ):
            return _release_staged_tensor
        if (module, name) == ("torch.storage", "_load_from_bytes") or (
            module in _REBUILD_MODULES and (module, name) in self.ALLOWED_GLOBALS
        ):
            return _Unread
        # Everything else is a type or plain data, still under SafeUnpickler's
        # allowlist.
        return super().find_class(module, name)


class _ScanUnpickler(_ReleaseUnpickler):
    """Unpickle a payload only to list the segments its reader unlinks."""

    def __init__(self, file):
        super().__init__(file)
        self.reader_owned: List[str] = []

    def find_class(self, module, name):
        if (module, name) == (
            "sglang.srt.utils.xpu_tensor_shm",
            "_rebuild_xpu_tensor_from_shm",
        ):
            return self._record
        return super().find_class(module, name)

    def _record(
        self,
        tensor_cls: type,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        requires_grad: bool,
        shm_name: str,
        nbytes: int,
        reader_unlinks: bool,
    ) -> _Unread:
        """_rebuild_xpu_tensor_from_shm for a payload being scanned."""
        _check_segment_name(shm_name)
        if reader_unlinks:
            self.reader_owned.append(shm_name)
        return _Unread()


def _reduce_tensor_maybe_xpu(tensor: torch.Tensor) -> Tuple[Callable, Tuple]:
    if (
        tensor.device.type == "xpu"
        and tensor.layout == torch.strided
        and not tensor.is_nested
        and tensor.is_leaf
    ):
        return _reduce_xpu_tensor(tensor)
    # Nested and sparse tensors reduce component-wise through this same module
    # global, and a non-leaf tensor gets torch's own autograd refusal.
    return reductions._reduce_tensor_before_xpu_patch(tensor)


def _reduce_xpu_tensor(tensor: torch.Tensor) -> Tuple[Callable, Tuple]:
    torch.utils.hooks.warn_if_has_hooks(tensor)
    staging = _scope.get()
    if staging is None:
        shm_name = _stage_to_shm(tensor.detach().contiguous(), producer_owned=False)
    else:
        shm_name = staging._stage(tensor)
    return (
        _rebuild_xpu_tensor_from_shm,
        (
            type(tensor),
            tuple(tensor.shape),
            tensor.dtype,
            tensor.requires_grad,
            shm_name,
            tensor.numel() * tensor.element_size(),
            staging is None or not staging.producer_owned,
        ),
    )


def _source_key(tensor: torch.Tensor) -> tuple:
    # The same bytes: valid only while nothing writes the tensor, which
    # serialize_per_reader guarantees by sharing only between its own copies.
    return (
        tensor.device,
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _stage_to_shm(source: torch.Tensor, producer_owned: bool) -> str:
    nbytes = source.numel() * source.element_size()
    # SharedMemory rejects size=0, and an empty tensor still needs a name.
    segment_bytes = max(nbytes, 1)
    shm = host = None
    try:
        shm = shared_memory.SharedMemory(
            create=True, size=segment_bytes, name=make_shm_name(_SEGMENT_KIND)
        )
        if sys.platform == "linux":
            # tmpfs pages are allocated at write time, so a full /dev/shm would
            # kill the process with SIGBUS; reserving turns that into ENOSPC.
            os.posix_fallocate(shm._fd, 0, segment_bytes)
        host = torch.frombuffer(shm.buf, dtype=torch.uint8)[:nbytes]
        host.copy_(source.reshape(-1).view(torch.uint8))
        # The device-to-host copy is stream-ordered; the bytes have to have
        # landed before the mapping is closed below and another process maps the
        # segment. Costs ~10-25us, because a copy into unpinned host memory has
        # already blocked in copy_() -- grouping these waits at the payload
        # boundary measured no faster and would hold every segment mapped.
        torch.xpu.current_stream(source.device).synchronize()
        host = None  # nothing may point into the mapping once it is closed
    except OSError as e:
        host = None
        _close_and_unlink(shm)
        raise RuntimeError(
            f"Failed to stage a {segment_bytes} B XPU tensor through shared "
            f"memory ({e}). XPU has no GPU tensor IPC, so /dev/shm holds one "
            f"host copy of every serialized tensor: enlarge /dev/shm or shrink "
            f"the weight-sync bucket size."
        ) from e
    except BaseException:
        host = None
        _close_and_unlink(shm)
        raise

    shm.close()
    if not producer_owned:
        # The consumer unlinks a hand-off payload, so stop tracking it here:
        # resource_tracker would unlink it at producer exit, before a consumer
        # that starts later has mapped it.
        resource_tracker.unregister(shm._name, "shared_memory")
    return shm.name


def _rebuild_xpu_tensor_from_shm(
    tensor_cls: type,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    requires_grad: bool,
    shm_name: str,
    nbytes: int,
    reader_unlinks: bool,
) -> torch.Tensor:
    """Map the staged segment onto this process' current XPU device.

    The producer's device index is deliberately not carried over: it is not
    meaningful under a different ZE_AFFINITY_MASK, and every consumer of a
    weight-sync payload wants the tensor on its own device anyway.
    """
    _check_segment_name(shm_name)
    try:
        mapping = _UntrackedMapping(shm_name)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Shared-memory segment {shm_name} holding a staged XPU tensor is "
            f"gone: a payload its reader unlinks may be read once, and only "
            f"where the producer's /dev/shm is mounted."
        ) from e

    device = torch.device("xpu", torch.xpu.current_device())
    host = None
    try:
        host = torch.frombuffer(mapping.buf, dtype=torch.uint8)[:nbytes]
        out = host.view(dtype).reshape(shape).to(device, copy=True)
        # Same as the producer's wait: the mapping goes away below, so the
        # host-to-device copy has to have drained first.
        torch.xpu.current_stream(device).synchronize()
    finally:
        host = None  # a view into the mapping would make close() raise
        mapping.close()
        if reader_unlinks:
            _unlink_untracked(shm_name)

    if tensor_cls is torch.nn.parameter.Parameter:
        # Integer tensors must get requires_grad through the constructor, as in
        # torch.multiprocessing.reductions.rebuild_cuda_tensor.
        return torch.nn.parameter.Parameter(out, requires_grad=requires_grad)
    out.requires_grad = requires_grad
    return out


def _release_staged_tensor(
    tensor_cls: type,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    requires_grad: bool,
    shm_name: str,
    nbytes: int,
    reader_unlinks: bool,
) -> _Unread:
    """_rebuild_xpu_tensor_from_shm for a payload being released unread."""
    _check_segment_name(shm_name)
    if reader_unlinks:
        _unlink_untracked(shm_name)
    return _Unread()


def _check_segment_name(shm_name: str) -> None:
    # The name arrives inside a pickle a client sends over HTTP (with the admin
    # key) or through the engine, and a reader reads what it names and may unlink
    # it, so accept only the shape _stage_to_shm produces.
    if not isinstance(shm_name, str) or not _SEGMENT_NAME.fullmatch(shm_name):
        raise RuntimeError(
            f"Refusing to map shared memory {shm_name!r}: not a staged XPU tensor segment"
        )


# Readers stay out of resource_tracker. A spawned scheduler shares its Engine's,
# so a reader that registered and unregistered would race the producer and the
# other readers for one entry. SharedMemory registers on attach before Python
# 3.13, and patching resource_tracker around it is process-wide and so not
# thread safe; readers map and unlink the segment the way SharedMemory does,
# minus the tracker.
class _UntrackedMapping:
    """A staged segment mapped for reading."""

    def __init__(self, name: str):
        fd = _posixshmem.shm_open("/" + name, os.O_RDWR, mode=0o600)
        try:
            self._mmap = mmap.mmap(fd, os.fstat(fd).st_size)
        finally:
            os.close(fd)
        self.buf = memoryview(self._mmap)

    def close(self) -> None:
        self.buf.release()
        self._mmap.close()


def _unlink_untracked(name: str) -> None:
    try:
        _posixshmem.shm_unlink("/" + name)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "Failed to unlink the staged XPU tensor segment %s", name, exc_info=True
        )


def _close_and_unlink(shm: Optional[shared_memory.SharedMemory]) -> None:
    if shm is None:
        return
    shm.close()
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "Failed to unlink the staged XPU tensor segment %s", shm.name, exc_info=True
        )


def _unlink_by_name(name: str) -> None:
    try:
        shm = shared_memory.SharedMemory(name=name)
    except FileNotFoundError:
        return
    except OSError:
        logger.warning(
            "Failed to reopen the staged XPU tensor segment %s", name, exc_info=True
        )
        return
    _close_and_unlink(shm)
