"""Device-local NPU streams shared by eager execution and graph capture.

Warmup only allocates streams. A worker waits for its producer on entry to
use_npu_stream. The caller must join before consuming results, using a recorded
event or an explicit wait. Qwen3 scopes eager CMO joins to one FFN. During
capture only a participating worker can be joined.
"""

import threading
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.srt.runtime_context import get_context

CMO_STREAM = "npu_cmo"
SHARED_EXPERT_STREAM = "npu_share"
INDEXER_WEIGHT_STREAM = "npu_indexer_weight"

_STREAM_LOCK = threading.RLock()
_STREAM_KEY_CACHE_MAX = 256
_STREAM_KEY_CACHE: dict[tuple[int, str], str] = {}


def _get_device_index(npu_mod) -> int:
    try:
        current_device = npu_mod.current_device
    except AttributeError:
        return 0
    return int(current_device())


def _streams():
    return get_context().resources.streams


def _stream_key(name: str, device_index: int) -> str:
    if isinstance(name, str):
        cache_key = (device_index, name)
        key = _STREAM_KEY_CACHE.get(cache_key)
        if key is not None:
            return key
        key = f"npu:{device_index}:{name}"
        if len(_STREAM_KEY_CACHE) < _STREAM_KEY_CACHE_MAX:
            with _STREAM_LOCK:
                if len(_STREAM_KEY_CACHE) < _STREAM_KEY_CACHE_MAX:
                    _STREAM_KEY_CACHE[cache_key] = key
        return key
    return f"npu:{device_index}:{name}"


def _get_or_create_stream(npu_mod, name: str, *, create: bool):
    device_index = _get_device_index(npu_mod)
    key = _stream_key(name, device_index)
    stream = _streams().get(key)
    if stream is not None or not create:
        return stream
    with _STREAM_LOCK:
        streams = _streams()
        stream = streams.get(key)
        if stream is None:
            stream = npu_mod.Stream()
            streams[key] = stream
        return stream


def get_npu_stream(name: str, *, create: bool = False):
    return _get_or_create_stream(torch.npu, name, create=create)


def set_npu_stream(name: str, stream) -> None:
    npu_mod = torch.npu
    device_index = _get_device_index(npu_mod)
    with _STREAM_LOCK:
        streams = _streams()
        key = _stream_key(name, device_index)
        if stream is None:
            streams.pop(key, None)
        else:
            stream_device = getattr(stream, "device_index", None)
            if (
                isinstance(stream_device, int)
                and not isinstance(stream_device, bool)
                and stream_device != device_index
            ):
                raise ValueError(
                    f"Stream device index {stream_device} does not match current "
                    f"NPU device {device_index} for {name!r}."
                )
            streams[key] = stream


def _is_capturing(npu_mod) -> bool:
    fn = getattr(npu_mod, "is_current_stream_capturing", None)
    return bool(fn is not None and fn())


def _is_stream_capturing(npu_mod, stream) -> bool:
    stream_cls = getattr(npu_mod, "Stream", None)
    if not isinstance(stream_cls, type) or not isinstance(stream, stream_cls):
        return True
    with npu_mod.stream(stream):
        return _is_capturing(npu_mod)


def wait_npu_stream(name: str) -> None:
    npu_mod = torch.npu
    stream = _get_or_create_stream(npu_mod, name, create=False)
    if stream is None:
        return
    if _is_capturing(npu_mod) and not _is_stream_capturing(npu_mod, stream):
        return
    npu_mod.current_stream().wait_stream(stream)


# Only a scoped FFN owns these eager forks. Explicit waits keep their
# existing semantics, including for streams supplied via set_cmo_stream().
_cmo_forks = ContextVar("cmo_forks", default=None)


@contextmanager
def join_cmo_after_ffn():
    """Join CMO work from boundary.prepare and the MLP (including hooks)."""
    if _is_capturing(torch.npu):
        # Keep the original capture-aware join. A break may have already
        # closed the segment that forked CMO.
        yield
        wait_cmo_stream()
        return

    token = _cmo_forks.set(())
    try:
        yield
    finally:
        forks = _cmo_forks.get()
        _cmo_forks.reset(token)
        for caller, side in forks:
            caller.wait_stream(side)


@contextmanager
def use_npu_stream(name: str):
    npu_mod = torch.npu
    stream = _get_or_create_stream(npu_mod, name, create=True)
    caller = npu_mod.current_stream()
    stream.wait_stream(caller)
    if name == CMO_STREAM and not torch.compiler.is_compiling():
        forks = _cmo_forks.get()
        if forks is not None and (caller, stream) not in forks:
            # The fork itself must be balanced even if a later hint fails.
            _cmo_forks.set((*forks, (caller, stream)))
    with npu_mod.stream(stream):
        yield stream


def warmup_npu_streams() -> None:
    if not hasattr(torch, "npu"):
        return
    for name in (CMO_STREAM, SHARED_EXPERT_STREAM, INDEXER_WEIGHT_STREAM):
        get_npu_stream(name, create=True)


def clear_npu_streams_for_test() -> None:
    with _STREAM_LOCK:
        _STREAM_KEY_CACHE.clear()
        streams = _streams()
        for key in [
            key for key in streams if isinstance(key, str) and key.startswith("npu:")
        ]:
            del streams[key]


def get_cmo_stream():
    """
    Cache Management Operation(CMO).
    Launch a new stream to prefetch the weight of matmul when running other
    AIV or communication kernels, aiming to overlap the memory access time.
    """
    return get_npu_stream(CMO_STREAM)


def set_cmo_stream(stream) -> None:
    set_npu_stream(CMO_STREAM, stream)


def wait_cmo_stream() -> None:
    wait_npu_stream(CMO_STREAM)


def get_share_stream():
    return get_npu_stream(SHARED_EXPERT_STREAM)


def set_share_stream(stream) -> None:
    set_npu_stream(SHARED_EXPERT_STREAM, stream)


def wait_share_stream() -> None:
    wait_npu_stream(SHARED_EXPERT_STREAM)


def _maybe_record_stream(tensor, stream, npu_mod) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "npu":
        return
    stream_cls = getattr(npu_mod, "Stream", None)
    if not isinstance(stream_cls, type) or not isinstance(stream, stream_cls):
        return
    tensor.record_stream(stream)


def _shared_expert_on_independent_stream(hidden_states, forward_func):
    npu_mod = torch.npu
    caller_stream = npu_mod.current_stream()
    capturing = _is_capturing(npu_mod)
    share_stream = _get_or_create_stream(npu_mod, SHARED_EXPERT_STREAM, create=True)
    share_stream.wait_stream(caller_stream)
    with npu_mod.stream(share_stream):
        out = forward_func(hidden_states)
        if not capturing:
            _maybe_record_stream(hidden_states, share_stream, npu_mod)
            _maybe_record_stream(out, caller_stream, npu_mod)
        return out


def shared_expert_on_independent_stream(hidden_states, forward_func):
    return _shared_expert_on_independent_stream(hidden_states, forward_func)


def process_shared_expert(hidden_states, forward_func):
    return _shared_expert_on_independent_stream(hidden_states, forward_func)


def get_indexer_weight_stream():
    return get_npu_stream(INDEXER_WEIGHT_STREAM, create=True)


def set_indexer_weight_stream(stream) -> None:
    set_npu_stream(INDEXER_WEIGHT_STREAM, stream)
