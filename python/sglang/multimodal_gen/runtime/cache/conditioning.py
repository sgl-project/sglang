# SPDX-License-Identifier: Apache-2.0
"""Exact conditioning reuse within grouped stages and across requests."""

import copy
import hashlib
import os
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from functools import wraps
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from PIL import Image

from sglang.multimodal_gen.runtime.distributed import (
    get_replica_group,
    get_tp_group,
    get_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    vae_fast_path_state,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import is_device_stream_capturing
from sglang.srt.utils.media_wire import encode_media

logger = init_logger(__name__)
_active_cache: ContextVar["ConditioningCache | None"] = ContextVar(
    "conditioning_cache", default=None
)
_refresh_cache: ContextVar[bool] = ContextVar(
    "refresh_conditioning_cache", default=False
)
_cross_request_cache: ContextVar[bool] = ContextVar(
    "cross_request_conditioning_cache", default=True
)
_prefer_cache: ContextVar[bool] = ContextVar("prefer_conditioning_cache", default=False)
_stage_encoder: ContextVar[object | None] = ContextVar("stage_encoder", default=None)
_container_types: set[type] = {DiagonalGaussianDistribution}
_live_caches = weakref.WeakSet()
_weights_epoch = 0


def invalidate_conditioning_caches(modules=None):
    """Invalidate before weight mutations, including partially failed updates."""
    global _weights_epoch
    _weights_epoch += 1
    parameters = (
        None
        if modules is None
        else {id(p) for module in modules for p in module.parameters()}
    )
    for cache in _live_caches:
        cache.invalidate(parameters)


def conditioning_weights_epoch():
    return _weights_epoch


def register_conditioning_container(cls):
    """Opt in a tensor-only posterior container whose fields can be copied."""
    _container_types.add(cls)
    return cls


_CACHE_MISS = object()


class Uncacheable(TypeError):
    pass


@contextmanager
def conditioning_cache_group(*, enabled):
    cache = _active_cache.get()
    if cache is None:
        yield
    else:
        with cache.group_scope(enabled=enabled):
            yield


@contextmanager
def use_gpu_conditioning_hash(*, enabled: bool = True):
    """Opt into GPU hashing; disabled scopes preserve the parent policy."""
    cache = _active_cache.get()
    if not enabled or cache is None:
        yield
        return
    token = cache._gpu_conditioning_hash.set(True)
    try:
        yield
    finally:
        cache._gpu_conditioning_hash.reset(token)


@contextmanager
def prefer_conditioning_cache():
    # retain reusable negative conditioning ahead of changing positive prompts
    token = _prefer_cache.set(True)
    try:
        yield
    finally:
        _prefer_cache.reset(token)


# Image-to-video VAE inputs are one image followed by all-zero frames, so most
# blocks of large CUDA inputs are zero. Hashing the nonzero-block bitmap and only
# those blocks still identifies every byte, without copying the zeros to host.
_SPARSE_HASH_BLOCK_BYTES = 64 * 1024
_SPARSE_HASH_MIN_BYTES = 16 * 1024 * 1024
# Bound on bookkeeping, not memory: the byte budget normally binds first, even
# for tiled VAE references that store one small entry per tile.
DEFAULT_CONDITIONING_CACHE_MAX_ENTRIES = 4096

# a key hashes every input byte on the request path (tens of MB per reference
# image), so large buffers hash in chunks on threads; hashlib releases the GIL
_DIGEST_CHUNK_BYTES = 2 * 1024 * 1024
_digest_pool = ThreadPoolExecutor(
    max_workers=min(8, os.cpu_count() or 1),
    thread_name_prefix="sgl-conditioning-digest",
)


def _sha256(chunk):
    return hashlib.sha256(chunk).digest()


def _digest(buffer):
    """SHA-256 of a byte buffer, or of its length and chunk digests when large"""
    data = memoryview(buffer).cast("B")
    if data.nbytes <= _DIGEST_CHUNK_BYTES:
        return _sha256(data)
    chunks = [
        data[start : start + _DIGEST_CHUNK_BYTES]
        for start in range(0, data.nbytes, _DIGEST_CHUNK_BYTES)
    ]
    digest = hashlib.sha256(data.nbytes.to_bytes(8, "little"))
    for chunk_digest in _digest_pool.map(_sha256, chunks):
        digest.update(chunk_digest)
    return digest.digest()


def _tensor_digest(tensor):
    data = tensor.reshape(-1).view(torch.uint8)
    if not data.is_cuda or data.numel() < _SPARSE_HASH_MIN_BYTES:
        return _digest(data.cpu().numpy())
    num_blocks = data.numel() // _SPARSE_HASH_BLOCK_BYTES
    split = num_blocks * _SPARSE_HASH_BLOCK_BYTES
    blocks = data[:split].view(num_blocks, _SPARSE_HASH_BLOCK_BYTES)
    nonzero = blocks.amax(dim=1).ne(0).cpu().numpy()
    digest = hashlib.sha256(nonzero.tobytes())
    edges = np.flatnonzero(np.diff(np.concatenate(([0], nonzero.view(np.int8), [0]))))
    for start, end in zip(edges[::2], edges[1::2]):
        digest.update(_digest(blocks[start:end].cpu().numpy()))
    digest.update(_digest(data[split:].cpu().numpy()))
    return digest.digest()


def _gpu_tensor_digest(tensor):
    if not tensor.is_cuda:
        return _tensor_digest(tensor)
    from sglang.kernels.ops.memory.gpu_tensor_hash_blake3 import gpu_tensor_blake3

    return gpu_tensor_blake3(tensor)


@dataclass(frozen=True, slots=True)
class DeferredCudaInput:
    """Contiguous CPU source, fingerprinted in the dtype consumed on CUDA."""

    host: torch.Tensor
    device: torch.device
    dtype: torch.dtype

    def digest(self):
        from blake3 import blake3

        source = self.host.view(-1)
        if source.dtype == self.dtype:
            return blake3(source.view(torch.uint8).numpy(), max_threads=4).digest()
        # Never keep a feature-sized BF16 staging buffer alive during the
        # forward. A blocking upload performs the same host-side conversion.
        digest = blake3(max_threads=4)
        for block in source.split(1 << 20):
            digest.update(block.to(self.dtype).view(torch.uint8).numpy())
        return digest.digest()

    @staticmethod
    def enabled(model):
        # HIP also uses torch.device("cuda"). Only NVIDIA copy/cast parity is tested.
        if torch.version.hip is not None or torch.version.cuda is None:
            return False
        cache = _inference_cache(model)
        return (
            cache is not None
            and cache.max_bytes > 0
            and model is not _stage_encoder.get()
            and cache._gpu_conditioning_hash.get()
        )

    @staticmethod
    def upload(kwargs):
        return {
            k: v.host.to(v.device, v.dtype) if isinstance(v, DeferredCudaInput) else v
            for k, v in kwargs.items()
        }


def _tensor_key(t, dtype, device, digest):
    return (
        "tensor",
        str(dtype),
        str(device),
        tuple(t.shape),
        tuple(t.stride()),
        digest,
    )


def _fingerprint(value):
    if isinstance(value, DeferredCudaInput):
        return _tensor_key(value.host, value.dtype, value.device, value.digest())
    if isinstance(value, torch.Tensor):
        if (
            type(value) is not torch.Tensor
            or value.layout != torch.strided
            or value.requires_grad
        ):
            raise Uncacheable("only dense inference tensors can be cached")
        cache = _active_cache.get()
        digest = (
            _gpu_tensor_digest
            if cache is not None and cache._gpu_conditioning_hash.get()
            else _tensor_digest
        )
        return _tensor_key(
            value, value.dtype, value.device, digest(value.detach().contiguous())
        )
    if isinstance(value, Image.Image):
        return (
            "image",
            value.mode,
            value.size,
            _digest(value.tobytes()),
            _fingerprint(value.getpalette()),
            _fingerprint(value.info.get("transparency")),
        )
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise Uncacheable("object arrays are not conditioning values")
        return (
            "array",
            value.dtype.str,
            value.shape,
            _digest(value.tobytes()),
        )
    if type(value) in (str, bytes, int, float, bool, type(None)):
        return (type(value).__name__, value)
    if isinstance(value, (torch.dtype, torch.device)):
        return (type(value).__name__, str(value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple((_fingerprint(k), _fingerprint(v)) for k, v in value.items()),
        )
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_fingerprint(v) for v in value))
    raise Uncacheable(f"unsupported conditioning input: {type(value).__name__}")


@dataclass
class _HostTensor:
    data: torch.Tensor
    device: torch.device


@dataclass
class _CacheEntry:
    output: object
    size: int
    ready: tuple[torch.cuda.Event, ...]
    owner: int
    preferred: bool
    device_resident: bool = False
    # stored by warmup and not yet hit by a served request
    provisional: bool = False

    @classmethod
    def snapshot(cls, output, size, owner, preferred, device_resident):
        tensors = {}
        copy_streams = {}

        def snapshot_tensor(t):
            if id(t) not in tensors:
                if t.device.type == "cuda":
                    copy_streams[t.device] = torch.cuda.current_stream(t.device)
                if device_resident:
                    stored = t.detach().clone()
                elif t.device.type == "cuda":
                    stored = torch.empty_like(t, device="cpu", pin_memory=True)
                    stored.copy_(t.detach(), non_blocking=True)
                else:
                    stored = t.detach().to("cpu", copy=True)
                tensors[id(t)] = (
                    stored if device_resident else _HostTensor(stored, t.device)
                )
            return tensors[id(t)]

        stored = _map_output(output, snapshot_tensor)
        # snapshot before downstream mutations on each producing stream
        ready = []
        for stream in copy_streams.values():
            event = torch.cuda.Event()
            event.record(stream)
            ready.append(event)
        return cls(stored, size, tuple(ready), owner, preferred, device_resident)

    def wait(self):
        if self.device_resident:
            for event in self.ready:
                torch.cuda.current_stream(event.device).wait_event(event)

            def record(t):
                if t.device.type == "cuda":
                    t.record_stream(torch.cuda.current_stream(t.device))
                return t

            _map_output(self.output, record)
            return
        for event in self.ready:
            event.synchronize()


@dataclass
class _GroupEntry:
    output: object
    owner: int
    copied_bytes: int
    streams: tuple[torch.cuda.Stream, ...]

    def wait(self):
        consumers = {}
        for producer in self.streams:
            consumer = torch.cuda.current_stream(producer.device)
            if consumer != producer:
                consumer.wait_stream(producer)
                consumers[producer.device] = consumer

        if not consumers:
            return

        def record(t):
            if t.device in consumers:
                t.record_stream(consumers[t.device])
            return t

        _map_output(self.output, record)


# One stage's group-tier entries; copied_bytes totals the private snapshots.
class _GroupEntries:
    def __init__(self):
        self._entries = {}
        self.copied_bytes = 0

    def __len__(self):
        return len(self._entries)

    def get(self, key):
        return self._entries.get(key)

    def items(self):
        return self._entries.items()

    def put(self, *, key, entry):
        self.remove(key)
        self._entries[key] = entry
        self.copied_bytes += entry.copied_bytes

    def remove(self, key):
        entry = self._entries.pop(key, None)
        if entry is not None:
            self.copied_bytes -= entry.copied_bytes

    def clear(self):
        self._entries.clear()
        self.copied_bytes = 0


def _copy_output(value, *, share_tensors=False):
    tensors = {}

    def copy_tensor(t):
        if id(t) not in tensors:
            tensors[id(t)] = t if share_tensors else t.clone()
        return tensors[id(t)]

    return _map_output(value, copy_tensor)


def _map_output(value, tensor_fn, *, restore=False):
    if isinstance(value, _HostTensor if restore else torch.Tensor):
        return tensor_fn(value)
    if type(value) in (str, bytes, int, float, bool, type(None)):
        return value
    if isinstance(value, (torch.dtype, torch.device)):
        return value
    # ModelOutput is both a dataclass and a dict. Reconstruct it as a dataclass
    # so attribute access and tuple indexing retain their original semantics.
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{
                field.name: _map_output(
                    vars(value)[field.name], tensor_fn, restore=restore
                )
                for field in fields(value)
            }
        )
    if type(value) in _container_types:
        result = copy.copy(value)
        for name, item in vars(value).items():
            setattr(result, name, _map_output(item, tensor_fn, restore=restore))
        return result
    if type(value) is dict:
        return {k: _map_output(v, tensor_fn, restore=restore) for k, v in value.items()}
    if type(value) is list:
        return [_map_output(v, tensor_fn, restore=restore) for v in value]
    if isinstance(value, tuple):
        items = [_map_output(v, tensor_fn, restore=restore) for v in value]
        return type(value)(*items) if type(value) is not tuple else tuple(items)
    raise Uncacheable(f"unsupported conditioning output: {type(value).__name__}")


class ConditioningCache:
    """One bounded cache per rank with host entries and device-hot conditioning."""

    def __init__(
        self,
        max_bytes: int,
        *,
        max_entries: int = DEFAULT_CONDITIONING_CACHE_MAX_ENTRIES,
    ):
        if max_bytes < 0:
            raise ValueError("conditioning cache capacity must be nonnegative")
        if max_entries < 1:
            raise ValueError("conditioning cache entry limit must be positive")
        _live_caches.add(self)
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.bytes = 0
        self.hits = self.misses = self.evictions = self.bypasses = 0
        # Least recently used first. Non-preferred keys keep the same order in
        # _normal_keys, the only entries a non-preferred store may evict.
        self._entries = OrderedDict()
        self._normal_keys = OrderedDict()
        self._normal_bytes = 0
        self._provisional_keys = set()
        self._models = weakref.WeakKeyDictionary()
        self._next_model = 0
        self._group_entries = ContextVar("conditioning_group_entries", default=None)
        self._gpu_conditioning_hash = ContextVar(
            "conditioning_gpu_conditioning_hash", default=False
        )
        self.group_hits = 0

    def clear(self):
        group_entries = self._group_entries.get()
        if group_entries is not None:
            group_entries.clear()
        for entry in self._entries.values():
            entry.wait()
        self._entries.clear()
        self._normal_keys.clear()
        self._provisional_keys.clear()
        self.bytes = self._normal_bytes = 0

    def _put(self, *, key, entry):
        if key in self._entries:
            self._pop(key)
        self._entries[key] = entry
        self.bytes += entry.size
        self._index(key=key, entry=entry)

    def _pop(self, key):
        entry = self._entries.pop(key)
        self._unindex(key=key, entry=entry)
        self.bytes -= entry.size
        return entry

    # Call after changing an entry's preferred/provisional flags.
    def _reindex(self, *, key, entry):
        self._unindex(key=key, entry=entry)
        self._entries.move_to_end(key)
        self._index(key=key, entry=entry)

    def _index(self, *, key, entry):
        if not entry.preferred:
            self._normal_keys[key] = None
            self._normal_bytes += entry.size
            if entry.provisional:
                self._provisional_keys.add(key)

    def _unindex(self, *, key, entry):
        if key in self._normal_keys:
            del self._normal_keys[key]
            self._normal_bytes -= entry.size
        self._provisional_keys.discard(key)

    # A non-preferred store may only evict non-preferred entries; False means no room.
    def _make_room(self, *, size: int, preferred: bool) -> bool:
        evictable = self._entries if preferred else self._normal_keys
        evictable_bytes = self.bytes if preferred else self._normal_bytes
        if size > self.max_bytes - self.bytes + evictable_bytes or (
            self._entries_full() and not evictable
        ):
            return False
        while evictable and (
            self.bytes + size > self.max_bytes or self._entries_full()
        ):
            self._pop(next(iter(evictable))).wait()
            self.evictions += 1
        return True

    def _entries_full(self) -> bool:
        return len(self._entries) >= self.max_entries

    def _recycle_provisional_entries(self):
        """Free warmup-only entries so served snapshots reuse their pinned blocks
        instead of pinning fresh pages (~0.3 ms/MB). Seeded negatives stay."""
        for key in list(self._provisional_keys):
            self._pop(key).wait()
            self.evictions += 1

    def invalidate(self, parameters):
        if parameters is None:
            self.clear()
            return
        # shared parameters invalidate both owners, including nested encoders
        owners = {
            identity
            for model, identity in self._models.items()
            if isinstance(model, torch.nn.Module)
            and any(id(p) in parameters for p in model.parameters())
        }
        for key, entry in list(self._entries.items()):
            if entry.owner in owners:
                self._pop(key).wait()
        group_entries = self._group_entries.get()
        if group_entries is not None:
            for key, entry in list(group_entries.items()):
                if entry.owner in owners:
                    group_entries.remove(key)

    def stats(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            bypasses=self.bypasses,
            entries=len(self._entries),
            bytes=self.bytes,
            group_hits=self.group_hits,
            device_bytes=sum(
                entry.size for entry in self._entries.values() if entry.device_resident
            ),
        )

    def _identity(self, owner):
        if owner not in self._models:
            self._models[owner] = self._next_model
            self._next_model += 1
        return self._models[owner]

    @contextmanager
    def group_scope(self, enabled=True):
        """Keep device results only while a stage executes a group of requests."""
        token = self._group_entries.set(_GroupEntries() if enabled else None)
        try:
            yield
        finally:
            self._group_entries.reset(token)

    def _remember_group(self, key, output, owner, share_in_group):
        entries = self._group_entries.get()
        if entries is None:
            return
        tensors = {}

        def visit(t):
            tensors[id(t)] = t
            return t

        _map_output(output, visit)
        size = (
            0
            if share_in_group
            else sum(t.numel() * t.element_size() for t in tensors.values())
        )
        # private snapshots must not retain unbounded intermediate encoder states
        if not share_in_group and (
            len(entries) >= self.max_entries
            or size + entries.copied_bytes > 512 * 1024**2
        ):
            return
        stored = _copy_output(output, share_tensors=share_in_group)
        streams = tuple(
            torch.cuda.current_stream(device)
            for device in {
                t.device for t in tensors.values() if t.device.type == "cuda"
            }
        )
        entries.put(key=key, entry=_GroupEntry(stored, owner, size, streams))

    @contextmanager
    def scope(self, enabled=True, *, refresh=False, cross_request=True):
        # Zero-capacity ranks still participate in encoder hit consensus.
        if refresh and self._group_entries.get() is not None:
            self._group_entries.get().clear()
        token = _active_cache.set(self if enabled else None)
        refresh_token = _refresh_cache.set(refresh or _refresh_cache.get())
        cross_request_token = _cross_request_cache.set(
            cross_request and _cross_request_cache.get()
        )
        try:
            yield
        finally:
            _cross_request_cache.reset(cross_request_token)
            _refresh_cache.reset(refresh_token)
            _active_cache.reset(token)

    def decoded_image(self, data: bytes, load):
        key = ("decoded_rgb", _digest(data))
        entry = self._entries.get(key)
        if entry is not None:
            self.hits += 1
            self._reindex(key=key, entry=entry)
            return entry.output.copy()

        self.misses += 1
        image = load(data)
        # PIL's RGB storage uses four bytes per pixel. Metadata may be mutable.
        size = image.width * image.height * 4
        if (
            image.mode == "RGB"
            and not image.info
            and self._make_room(size=size, preferred=False)
        ):
            self._put(
                key=key,
                entry=_CacheEntry(
                    image.copy(), size, ready=(), owner=-1, preferred=False
                ),
            )
        return image

    def run(
        self,
        model,
        method,
        args,
        kwargs,
        compute: Callable,
        group=None,
        *,
        nested=False,
        namespace=None,
        share_in_group=False,
        cross_request=True,
        keep_on_device=False,
    ):
        cross_request = cross_request and _cross_request_cache.get()
        if not cross_request and self._group_entries.get() is None:
            return compute()
        key = self._cache_key(
            model,
            method,
            args,
            kwargs,
            namespace=namespace,
            cross_request=cross_request,
            share_in_group=share_in_group,
        )
        hit = self._lookup(
            model,
            method,
            key,
            group=group,
            cross_request=cross_request,
            share_in_group=share_in_group,
            keep_on_device=keep_on_device,
        )
        if hit is not _CACHE_MISS:
            return hit
        if key is None:
            self.bypasses += 1
            return compute()
        self.misses += 1
        # A VLM may reuse image features even when its joint text/image key
        # misses. VAE delegates share one outer posterior entry instead.
        with self.scope(enabled=nested):
            output = compute()
        return self._store(
            model,
            method,
            key,
            output,
            cross_request=cross_request,
            share_in_group=share_in_group,
            keep_on_device=keep_on_device,
        )

    def _cache_key(
        self,
        model,
        method,
        args,
        kwargs,
        *,
        namespace=None,
        cross_request=True,
        share_in_group=False,
    ):
        group_entries = self._group_entries.get()
        try:
            if (not cross_request or not self.max_bytes) and group_entries is None:
                raise Uncacheable("cache disabled")
            if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
                raise Uncacheable("stateful autoregressive encoding")
            parameter = next(model.parameters(), None)
            precision = str(parameter.dtype) if parameter is not None else None
            key = (
                self._identity(model),
                self._identity(namespace) if namespace is not None else None,
                method,
                share_in_group,
                precision,
                torch.is_autocast_enabled("cuda"),
                torch.get_autocast_dtype("cuda"),
                torch.is_autocast_enabled("cpu"),
                torch.get_autocast_dtype("cpu"),
                _fingerprint(args),
                _fingerprint(kwargs),
            )
            return hashlib.sha256(encode_media(key)).digest()
        except Uncacheable:
            return None

    def _lookup(
        self,
        model,
        method,
        key,
        *,
        group=None,
        cross_request=True,
        share_in_group=False,
        keep_on_device=False,
    ):
        group_entries = self._group_entries.get()
        entry = self._entries.get(key) if cross_request else None
        group_entry = group_entries.get(key) if group_entries is not None else None
        hit = group_entry is not None or (
            entry is not None and not _refresh_cache.get()
        )
        if group is not None and group.world_size > 1:
            # Encoders may issue TP/folding collectives. A rank-local eviction
            # must never leave another rank returning early from the encoder.
            flag = torch.tensor(int(hit), dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
            hit = bool(flag.item())
        if hit:
            self.hits += 1
            if entry is not None:
                entry.preferred |= _prefer_cache.get()
                if not _refresh_cache.get():
                    entry.provisional = False
                self._reindex(key=key, entry=entry)
            if group_entry is not None:
                self.group_hits += 1
                group_entry.wait()
                return _copy_output(group_entry.output, share_tensors=share_in_group)
            entry.wait()
            logger.debug("Conditioning cache hit: %s.%s", type(model).__name__, method)
            restored = {}

            def restore(t):
                if id(t) not in restored:
                    restored[id(t)] = t.data.to(t.device, copy=True, non_blocking=True)
                return restored[id(t)]

            output = (
                _copy_output(entry.output)
                if entry.device_resident
                else _map_output(entry.output, restore, restore=True)
            )
            if keep_on_device and not entry.device_resident:
                self._put(
                    key=key,
                    entry=_CacheEntry.snapshot(
                        output, entry.size, entry.owner, True, True
                    ),
                )
            self._remember_group(key, output, entry.owner, share_in_group)
            return output
        return _CACHE_MISS

    def _store(
        self,
        model,
        method,
        key,
        output,
        *,
        cross_request=True,
        share_in_group=False,
        keep_on_device=False,
    ):
        try:
            size = 0
            seen = set()

            def count(t):
                nonlocal size
                if id(t) not in seen:
                    size += t.numel() * t.element_size()
                    seen.add(id(t))
                if type(t) is not torch.Tensor or t.requires_grad:
                    raise Uncacheable("autograd output")
                return t

            _map_output(output, count)
            self._remember_group(key, output, self._identity(model), share_in_group)
            if not cross_request or not size or size > self.max_bytes:
                self.bypasses += 1
                return output
        except Uncacheable:
            self.bypasses += 1
            return output
        if key in self._entries:
            self._pop(key).wait()
        refresh = _refresh_cache.get()
        if not refresh and self._provisional_keys:
            self._recycle_provisional_entries()
        preferred = _prefer_cache.get()
        if not self._make_room(size=size, preferred=preferred):
            self.bypasses += 1
            return output
        entry = _CacheEntry.snapshot(
            output, size, self._identity(model), preferred, keep_on_device
        )
        entry.provisional = refresh
        self._put(key=key, entry=entry)
        logger.debug(
            "Conditioning cache store: %s.%s, %d bytes",
            type(model).__name__,
            method,
            size,
        )
        return output


def cached_condition_image(source, load):
    """Decode a local PNG upload against the worker's conditioning budget."""
    cache = _active_cache.get()
    if (
        cache is None
        or not cache.max_bytes
        or not _cross_request_cache.get()
        or _refresh_cache.get()
        or not isinstance(source, str)
        or not source.lower().endswith(".png")
        or not os.path.isfile(source)
    ):
        return load(source)
    with open(source, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > cache.max_bytes:
            return load(source)
        # Hash and decode the same bytes even if the upload path is replaced.
        data = stream.read(size + 1)
        if len(data) > size:
            return load(source)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return load(data)
    return cache.decoded_image(data, load)


def _inference_cache(model, *, share_in_group=False, cross_request=True):
    if torch.compiler.is_compiling():
        return None
    cache = _active_cache.get()
    if cache is None or model.training or torch.is_grad_enabled():
        return None
    # FSDP reuses only consumed stage outputs, never sharded intermediate states
    if not (cross_request and _cross_request_cache.get()) and (
        not share_in_group or cache._group_entries.get() is None
    ):
        return None
    # graph capture cannot hash or copy device values through host memory
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    if current_platform.is_npu() and is_device_stream_capturing(
        current_platform.get_local_torch_device()
    ):
        return None
    return cache


def cached_encoder_call(
    model,
    args,
    kwargs,
    compute,
    group=None,
    *,
    namespace=None,
    nested=True,
    share_in_group=False,
    cross_request=True,
):
    if torch.compiler.is_compiling():
        return compute()
    # only consumed negative conditioning is device-hot; raw hidden states and
    # other encoder boundaries keep their host-cache policy
    keep_on_device = namespace is not None and share_in_group and _prefer_cache.get()
    cross_request = cross_request or keep_on_device
    cache = _inference_cache(
        model, share_in_group=share_in_group, cross_request=cross_request
    )
    if (
        cache is None
        or model is _stage_encoder.get()
        or kwargs.get("use_cache")
        or kwargs.get("past_key_values") is not None
    ):
        return compute()

    if not _cross_request_cache.get() and model_parallel_is_initialized():
        # the encoder's TP group may not cover its FSDP shard group
        group = get_replica_group()

    def compute_conditioning():
        # a stage owns the consumed output; preserve nested vision-method caches
        token = _stage_encoder.set(model)
        try:
            return compute()
        finally:
            _stage_encoder.reset(token)

    return cache.run(
        model,
        "forward",
        args,
        kwargs,
        compute_conditioning if namespace is not None and cross_request else compute,
        group,
        nested=nested,
        namespace=namespace,
        share_in_group=share_in_group,
        cross_request=cross_request,
        keep_on_device=keep_on_device,
    )


def cached_conditioning(fn):
    """Cache a deterministic conditioning method on the current encoder TP group."""

    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        cache = _inference_cache(self)
        if cache is None:
            return fn(self, *args, **kwargs)
        group = get_tp_group() if model_parallel_is_initialized() else None
        return cache.run(
            self, fn.__name__, args, kwargs, lambda: fn(self, *args, **kwargs), group
        )

    return wrapped


def cached_image_features(model, encode, pixel_values, image_grid_thw):
    """Cache individual packed images and encode all missing references together."""
    cache = _inference_cache(model)
    # Sharded encoders need the batch-wide hit vote. Changing ViT batch
    # shapes can also change BF16 rounding in deterministic runs.
    if (
        cache is None
        or image_grid_thw is None
        or not cache.max_bytes
        or torch.are_deterministic_algorithms_enabled()
        or get_bool_env_var("SGLANG_ENABLE_DETERMINISTIC_INFERENCE")
        or (model_parallel_is_initialized() and get_tp_group().world_size > 1)
    ):
        return encode(pixel_values, image_grid_thw)

    grid = image_grid_thw.cpu()
    images = pixel_values.split(grid.prod(-1).tolist())
    method = encode.__name__ + ".image"
    keys = [
        cache._cache_key(model, method, (image, row), {})
        for image, row in zip(images, grid, strict=True)
    ]
    if not keys or None in keys:
        return encode(pixel_values, image_grid_thw)

    features = {}
    missing = []
    for i, key in enumerate(keys):
        if key in features:
            continue
        features[key] = cache._lookup(model, method, key)
        if features[key] is _CACHE_MISS:
            missing.append(i)

    if missing:
        if len(missing) == len(images):
            pixels, layout = pixel_values, grid
        else:
            pixels = torch.cat([images[i] for i in missing])
            layout = grid[missing]
        cache.misses += len(missing)
        with cache.scope(enabled=False):
            outputs = encode(pixels, layout)
        for i, output in zip(missing, outputs, strict=True):
            features[keys[i]] = cache._store(model, method, keys[i], output)
    return tuple(features[key] for key in keys)


def cached_vae_encode(fn):
    """Cache the posterior, before sample()/mode() and latent normalization.

    Distributed VAEs bypass this cache unless the decorated method explicitly
    guarantees rank-local computation. A cache hit must not skip collectives
    that another rank still enters.
    """

    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        cache = _inference_cache(self)
        if cache is None or (
            model_parallel_is_initialized()
            and get_world_size() > 1
            and not getattr(self, "conditioning_encode_is_rank_local", False)
        ):
            return fn(self, *args, **kwargs)
        return cache.run(
            self,
            fn.__name__,
            (args, _vae_numeric_settings(self)),
            kwargs,
            lambda: fn(self, *args, **kwargs),
        )

    return wrapped


def _vae_numeric_settings(vae):
    # Tiling, slicing, and optional fast paths can change numerical results
    # without changing x.
    settings = {
        name: value
        for name, value in vars(vae).items()
        if name.startswith(
            (
                "use_",
                "tile_",
                "blend_",
                "parallel_",
                "spatial_compression",
                "temporal_compression",
            )
        )
        and type(value) in (int, float, bool, str, type(None))
    }
    settings["vae_fast_path"] = vae_fast_path_state(vae)
    return settings


def cached_vae_call(vae, method, args, compute, *, group=None, nested=False):
    """Cache a deterministic result derived from ``vae`` across requests.

    When ``compute`` issues collectives, ``group`` must hold every rank that
    runs it, so those ranks agree on hit or miss. A nested miss can reuse
    independently cacheable work, such as unchanged spatial tiles.
    """
    cache = _inference_cache(vae)
    if cache is None:
        return compute()
    return cache.run(
        vae,
        method,
        (args, _vae_numeric_settings(vae)),
        {},
        compute,
        group,
        nested=nested,
    )


class ConditioningEncoderMixin:
    """Cache replicated encoders without adding a module or altering state_dict."""

    def __call__(self, *args, **kwargs):
        forward = super().__call__
        return cached_encoder_call(self, args, kwargs, lambda: forward(*args, **kwargs))
