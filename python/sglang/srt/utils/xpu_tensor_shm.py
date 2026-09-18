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
    producer owns the segments: a tensor serialized once per rank is staged
    once (an inference tensor, which keeps no version counter, once per rank),
    and leaving the block unlinks exactly what it staged, whether or not anyone
    read it.
  * Otherwise the reader unlinks it, after reading it or after turning the
    request down unread (release_unread), and the tokenizer does for a request
    it turns down before dispatch, which reaches no reader. Stage 0 replies for
    the engine while later stages may still be loading, and a LoRA load's TP0
    replies without waiting for the other TP ranks, so the producer cannot
    tell. This covers producers that hand a payload off and return
    (``weight_sync.utils.update_weights`` on its non-root ranks); a crash between
    staging and loading leaves such a payload's segment in /dev/shm.

TODO(siju-samuel): drop this module once ``reduce_tensor`` routes XPU tensors
(https://github.com/intel/torch-xpu-ops/issues/1678).
"""

import contextlib
import contextvars
import logging
import os
import re
import sys
from multiprocessing import resource_tracker, shared_memory
from typing import Any, Callable, Dict, Iterator, Optional, Tuple
from unittest.mock import patch

import torch
from torch.multiprocessing import reductions

from sglang.srt.utils.device import is_xpu
from sglang.srt.utils.serialization import MultiprocessingSerializer
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

logger = logging.getLogger(__name__)

_is_xpu = is_xpu()

_SEGMENT_KIND = "xputensor"
# make_shm_name("xputensor") -> sgl_shm_xputensor_<pid>_<8 hex>
_SEGMENT_NAME = re.compile(rf"sgl_shm_{_SEGMENT_KIND}_\d+_[0-9a-f]{{8}}")

# Source key -> (segment name, source tensor) for the innermost open scope. Holding
# the tensor keeps its storage address from being reused while the scope is open,
# which is what makes the address a sound dedup key.
_scope: contextvars.ContextVar[Optional[Dict[tuple, Tuple[str, torch.Tensor]]]] = (
    contextvars.ContextVar("xpu_tensor_shm_scope", default=None)
)
# Set by release_unread: rebuilding then only unlinks the segment, without the copy.
_releasing: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "xpu_tensor_shm_releasing", default=False
)


def monkey_patch_xpu_tensor_reductions() -> None:
    """Make ForkingPickler stage XPU tensors through host SHM. Idempotent."""
    if not _is_xpu or hasattr(reductions, "_reduce_tensor_before_xpu_patch"):
        return

    reductions._reduce_tensor_before_xpu_patch = reductions.reduce_tensor
    reductions.reduce_tensor = _reduce_tensor_maybe_xpu
    reductions.init_reductions()
    logger.info(
        "XPU has no GPU tensor IPC: serialized XPU tensors are staged through "
        "host shared memory."
    )


@contextlib.contextmanager
def staged_xpu_segments(producer_owned: bool) -> Iterator[None]:
    """Decide who unlinks the shared memory behind XPU tensors serialized in the
    block.

    Wrap both the serialization and the request that carries the payloads. Pass
    ``producer_owned=True`` only if that request returns after every reader is
    done -- one pipeline stage, and a handler whose replying rank waits on a TP
    barrier first, as update_weights_from_tensor's does. The block then unlinks
    the segments on exit, no reader unlinks them, and a tensor serialized more
    than once in the block shares one segment, unless it is an inference tensor.
    Otherwise each payload's reader unlinks it: later pipeline stages, or the
    other TP ranks of a handler with no such barrier, may still be reading when
    the request returns. Scopes nest; the innermost one decides. A no-op off XPU.
    """
    monkey_patch_xpu_tensor_reductions()
    staged: Optional[Dict[tuple, Tuple[str, torch.Tensor]]] = (
        {} if producer_owned else None
    )
    token = _scope.set(staged)
    try:
        yield
    finally:
        _scope.reset(token)
        for name, _ in (staged or {}).values():
            _unlink_by_name(name)


def release_unread(payload: bytes) -> Optional[Any]:
    """Unlink the segments of a payload its one reader turns down unread.

    A segment its reader unlinks goes away only when that reader rebuilds it, so
    whoever turns a request down before its reader deserializes it -- the
    tokenizer before dispatch, or a rank with no weight-update session open or
    none of the selected runners on its stage -- must release the payload, or
    each such rejection leaks a host copy of the bucket.
    Returns the payload with every staged tensor as a meta placeholder, for the
    caller to release any per-rank payloads nested in it, or None off XPU.
    Best effort: the caller is already answering with an error, so a failure
    here is logged rather than raised.
    """
    if not _is_xpu:
        return None
    token = _releasing.set(True)
    try:
        return MultiprocessingSerializer.deserialize(payload)
    except Exception:
        logger.warning("Failed to release an unread XPU tensor payload", exc_info=True)
        return None
    finally:
        _releasing.reset(token)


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
    staged = _scope.get()
    if staged is None:
        shm_name = _stage_to_shm(tensor.detach().contiguous(), producer_owned=False)
    else:
        key = _source_key(tensor)
        if key not in staged:
            name = _stage_to_shm(tensor.detach().contiguous(), producer_owned=True)
            staged[key] = (name, tensor)
        shm_name = staged[key][0]
    return (
        _rebuild_xpu_tensor_from_shm,
        (
            type(tensor),
            tuple(tensor.shape),
            tensor.dtype,
            tensor.requires_grad,
            shm_name,
            tensor.numel() * tensor.element_size(),
            staged is None,
        ),
    )


def _source_key(tensor: torch.Tensor) -> tuple:
    if tensor.is_inference():
        # An inference tensor keeps no version counter to notice an in-place
        # write by, so it shares no segment: a fresh key stages it every time.
        return (object(),)
    # _version moves on every in-place write, so a tensor modified between two
    # serializations in one scope is staged again rather than served stale.
    return (
        tensor.device,
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor._version,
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
    # The name arrives inside a pickle from an unauthenticated-by-default request
    # path, and this function reads what it names and may unlink it, so accept
    # only the shape _stage_to_shm produces.
    if not _SEGMENT_NAME.fullmatch(shm_name):
        raise RuntimeError(
            f"Refusing to map shared memory {shm_name!r}: not a staged XPU tensor segment"
        )
    if _releasing.get():
        if reader_unlinks:
            _unlink_unread(shm_name)
        return torch.empty(shape, dtype=dtype, device="meta")

    try:
        shm = _attach_untracked(shm_name)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Shared-memory segment {shm_name} holding a staged XPU tensor is "
            f"gone: a payload its reader unlinks may be read once, and only on "
            f"the node that produced it."
        ) from e

    device = torch.device("xpu", torch.xpu.current_device())
    host = None
    try:
        host = torch.frombuffer(shm.buf, dtype=torch.uint8)[:nbytes]
        out = host.view(dtype).reshape(shape).to(device, copy=True)
        # Same as the producer's wait: the mapping goes away below, so the
        # host-to-device copy has to have drained first.
        torch.xpu.current_stream(device).synchronize()
    finally:
        host = None  # a view into the mapping would make close() raise
        shm.close()
        if reader_unlinks:
            _unlink_untracked(shm)

    if tensor_cls is torch.nn.parameter.Parameter:
        # Integer tensors must get requires_grad through the constructor, as in
        # torch.multiprocessing.reductions.rebuild_cuda_tensor.
        return torch.nn.parameter.Parameter(out, requires_grad=requires_grad)
    out.requires_grad = requires_grad
    return out


def _unlink_unread(shm_name: str) -> None:
    try:
        shm = _attach_untracked(shm_name)
    except FileNotFoundError:
        return
    shm.close()
    _unlink_untracked(shm)


# A spawned scheduler shares its Engine's resource_tracker, so a reader that
# registered and unregistered would race the producer and the other readers for
# one entry. Readers stay out of it; Python < 3.13 cannot attach untracked.
def _attach_untracked(name: str) -> shared_memory.SharedMemory:
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
        return shared_memory.SharedMemory(name=name)


def _unlink_untracked(shm: shared_memory.SharedMemory) -> None:
    try:
        if sys.version_info >= (3, 13):
            shm.unlink()  # attached with track=False, so this skips the tracker
        else:
            with patch(
                "multiprocessing.resource_tracker.unregister", lambda *a, **k: None
            ):
                shm.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning(
            "Failed to unlink the staged XPU tensor segment %s", shm.name, exc_info=True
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
