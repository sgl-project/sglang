"""The vision `auto` attention backend: for each shape bucket, the fastest kernel
this GPU runs, measured while a layer shape serves its first vision forward.

A bucket is one doubling of the longest segment and one of the total tokens, and
whether the segments are equal. A kernel replaces the platform default for a
bucket only when it is at least 5% faster back to back and no slower on the GPU
at the bucket's largest layout, and no slower in either timing at the bucket's
two extremes, where rankings flip with the number of waves. Kernels within 5%
of each other at the largest layout are settled by their worst ratio to the
default across it and the extremes. A kernel that pays a compile for each
new exact shape (cuDNN SDPA) must also earn it back within one forward: its
smallest saving per call, times the calls a forward makes in the bucket, has to
cover the compile. Until a forward has been counted, the fastest kernel without
such a cost stands in.

Kernels are timed only during the first forward of a layer shape, which a
server's warmup request runs: on the buckets that forward meets and on a set of
image, video and window layouts, always on synthetic inputs, never on the
forward's own tensors. A bucket that could not be timed then, or is first met
later, runs the default and is recorded, to be timed on the next start.
Decisions are kept on disk per GPU and software stack
(`SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR`), so a later start only runs each
chosen kernel once to load it.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import importlib.metadata
import itertools
import logging
import math
import os
import tempfile
import time
from typing import Any, Callable, Iterable, Optional

import msgspec
import torch
import torch.nn as nn

from sglang.srt.environ import envs
from sglang.srt.layers.attention.measured_choice import (
    Measurement,
    choose_fastest,
    no_slower,
    outputs_agree,
    replaces_incumbent,
    time_round,
)
from sglang.srt.layers.attention.vision import (
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    QKV_BACKEND_IMPL,
    VisionAttentionBackend,
    VisionAttentionMetadata,
    VisionFlashInferAttention,
    VisionSdpaAttention,
    _get_cu_seqlens_for_shape,
    prepare_flashinfer_cudnn_vision_attention_metadata,
    resolve_precomputed_max_seqlen,
    resolve_seqlens,
)
from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

# (segment length, segments) timed in a layer shape's first forward: one image
# of 256 to 64k patches (Qwen3.5: 224^2 to its 16.7 MP cap); a few frames, then
# 30 s to 2 min of video at 2 fps; windowed attention over images of about 1, 4
# and 13 MP.
_WARMUP_LAYOUTS = (
    *((1 << power, 1) for power in range(8, 17)),
    (1024, 8),
    (4096, 4),
    (1024, 128),
    (2048, 64),
    (2048, 128),
    (4096, 32),
    (64, 64),
    (64, 256),
    (64, 1024),
)
# bf16 kernels of the same attention differ by a few 1e-3 in relative L2.
_MAX_RELATIVE_L2 = 0.02
# Measured: the time ratio of two close kernels (fa3/fa4 on H200, fa4/cuDNN on
# B200) drifts by about 4% over minutes of load, so smaller gains are not real.
_MIN_RELATIVE_GAIN = 0.05
# Measured: kernels without a per-shape compile (fa2/3/4, triton) take at most
# this much longer on their first call of a new shape.
_NEW_SHAPE_NOISE_MS = 0.5
# A synthetic layout is timed only if this many copies of its q fit in what
# the caching allocator can still hand out: the packed qkv, an output per
# kernel compared, and the dense copies some kernels make.
_LAYOUT_MEMORY_COPIES = 12
_NEVER = 1 << 62

_HALF_DTYPES = (torch.float16, torch.bfloat16)


class _EdgeDoesNotFit(Exception):
    pass


class _Decision(msgspec.Struct, frozen=True):
    """A bucket's kernel: ``best`` once a forward is known to make at least
    ``required_calls`` calls in the bucket, enough to repay its compile for a
    new shape; else ``fallback``, which has no such compile."""

    fallback: str
    best: str
    required_calls: int = 0

    def pick(self, calls_per_forward: int) -> str:
        return self.best if calls_per_forward >= self.required_calls else self.fallback


class _LayerShapeState(msgspec.Struct):
    """The first forward of a layer shape; ``calls_per_forward`` is set once a
    layer calls again, and from then on nothing is timed."""

    calls_per_forward: Optional[int] = None
    layers: set[int] = set()
    # id of a call's cu_seqlens -> calls passing it in the forward counted
    calls: dict[int, int] = {}
    # segment lengths some kernel has run at this layer shape
    timed_lengths: set[int] = set()
    # Only completed probes can replace pending buckets on disk.
    measured: dict[tuple, _Decision] = {}


# bucket key -> decision
_DECISIONS: dict[tuple, _Decision] = {}
_STATES: dict[tuple, _LayerShapeState] = {}
# one object per distinct layer shape, so a layer's shape compares by identity
_LAYER_SHAPES: dict[tuple, tuple] = {}
# (forward metadata, cu_seqlens, layer shape, backend name) of the last decided
# call: the other layers of the same vision forward reuse it without a lookup.
_last_choice: tuple = (None, None, None, None)
_LAYER_IDS = itertools.count()


def candidate_backends(*, incumbent: str, head_dim: int) -> list[str]:
    """Backends that may stand in for ``incumbent`` on this GPU.

    Only kernels run at these head sizes on this GPU generation are offered:
    one that faults takes the CUDA context with it, which no timing recovers.
    """
    major, minor = torch.cuda.get_device_capability()
    names = ["triton_attn", "sdpa"]
    if major >= 8 and head_dim % 8 == 0 and head_dim <= 256:
        names.append("fa2")
        if major == 9:
            names.append("fa3")
        if major in (9, 10, 12) and _fa4_available():
            names.append("fa4")
        if (major, minor) in ((10, 0), (12, 0)) and _flashinfer_cudnn_available():
            names.append("flashinfer_cudnn")
    return [name for name in names if name != incumbent]


@functools.lru_cache(maxsize=1)
def _fa4_available() -> bool:
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            is_flash_attention_v4_available,
        )
    except ImportError:
        return False
    return is_flash_attention_v4_available()


@functools.lru_cache(maxsize=1)
def _flashinfer_cudnn_available() -> bool:
    if not get_platform().has_flashinfer:
        return False
    try:
        from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache  # noqa: F401
    except ImportError:
        return False
    return True


def _bucket(n: int) -> int:
    return (max(n, 1) - 1).bit_length()


class _DenseFlashInferCudnn(nn.Module):
    """FlashInfer's cuDNN prefill for callers that prepare only cu_seqlens: it
    takes dense copies of q/k/v and the packed element offsets derived here."""

    # cu_seqlens tensor, elements per token, and the metadata derived from them;
    # one entry serves every layer of a vision forward.
    _cached: tuple[Optional[torch.Tensor], int, Optional[VisionAttentionMetadata]] = (
        None,
        0,
        None,
    )

    def __init__(self, **kwargs):
        super().__init__()
        self._inner = VisionFlashInferAttention()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Any,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        if forward_metadata is not None:
            cu_seqlens_gpu = forward_metadata.cu_seqlens
            max_seqlen = forward_metadata.max_seqlen
        else:
            cu_seqlens_gpu = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            max_seqlen = kwargs["max_seqlen"]
        elem_per_token = q.shape[1] * q.shape[2]
        cached_cu_seqlens, cached_elems, metadata = _DenseFlashInferCudnn._cached
        if cached_cu_seqlens is not cu_seqlens_gpu or cached_elems != elem_per_token:
            metadata = prepare_flashinfer_cudnn_vision_attention_metadata(
                cu_seqlens_gpu,
                q.device,
                elem_per_token=elem_per_token,
                max_seqlen=max_seqlen,
            )
            _DenseFlashInferCudnn._cached = (cu_seqlens_gpu, elem_per_token, metadata)
        # from the caching allocator per call, so a kernel that is only timed
        # holds no memory afterwards
        self._inner.workspace_buffer = torch.empty(
            FLASHINFER_WORKSPACE_SIZE_BYTES, dtype=torch.uint8, device=q.device
        )
        try:
            return self._inner.forward(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                cu_seqlens=None,
                bsz=bsz,
                seq_len=seq_len,
                softmax_scale=softmax_scale,
                forward_metadata=metadata,
            )
        finally:
            # a candidate that raised is rejected, and must not keep the buffer
            self._inner.workspace_buffer = None


class _CallerOwned(nn.Module):
    """A caller's `VisionAttentionBackend`, taking the call named backends take."""

    def __init__(self, backend: VisionAttentionBackend):
        super().__init__()
        self._backend = backend

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        if not self._backend.accepts_strided_qkv:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        return self._backend.forward(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            forward_metadata=forward_metadata,
        )


_IMPL = {**QKV_BACKEND_IMPL, "flashinfer_cudnn": _DenseFlashInferCudnn}


class VisionAutoAttention(nn.Module):
    """Runs, per shape bucket, the fastest of ``incumbent`` and the backends
    `candidate_backends` offers.

    ``incumbent`` names a backend of `QKV_BACKEND_IMPL`, or labels
    ``incumbent_backend``, a caller-owned kernel. Calls no other backend could
    take (masks, sinks, windows, CUDA graph capture, non-half dtypes) go to the
    incumbent untouched.
    """

    def __init__(
        self,
        *,
        incumbent: str,
        incumbent_backend: Optional[VisionAttentionBackend] = None,
        one_image_per_call: bool = False,
        **ctor_kwargs,
    ):
        super().__init__()
        self._incumbent = incumbent
        self._flatten_batch = ctor_kwargs.get("flatten_batch", False)
        self._maskless_sdpa = (
            not ctor_kwargs.get("softmax_in_single_precision", False)
            and ctor_kwargs["num_heads"] == ctor_kwargs["num_kv_heads"]
        )
        self._layer_id = next(_LAYER_IDS)
        self._layer_shape: Optional[tuple] = None
        self._backends: dict[str, nn.Module] = {
            incumbent: (
                _CallerOwned(incumbent_backend)
                if incumbent_backend is not None
                else QKV_BACKEND_IMPL[incumbent](**ctor_kwargs)
            )
        }
        for name in candidate_backends(
            incumbent=incumbent, head_dim=ctor_kwargs["head_dim"]
        ):
            try:
                self._backends[name] = _IMPL[name](**ctor_kwargs)
            except Exception as exc:
                logger.debug("vision attention auto: %s unavailable (%s)", name, exc)
        # Layers with different successful constructors cannot share decisions.
        self._backend_names = tuple(sorted(self._backends))
        # Gemma 3 slices the input per image even when the backend accepts batches.
        self._one_image_per_call = one_image_per_call or (
            isinstance(self._backends[incumbent], VisionSdpaAttention)
            and self._flatten_batch
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Any,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        # caller-owned layouts travel in the metadata alone
        if cu_seqlens is None and forward_metadata is not None:
            cu_seqlens = forward_metadata.cu_seqlens
        call = dict(
            q=q,
            k=k,
            v=v,
            cu_seqlens=cu_seqlens,
            bsz=bsz,
            seq_len=seq_len,
            softmax_scale=softmax_scale,
            forward_metadata=forward_metadata,
            **kwargs,
        )
        backend = self.decided_for(
            forward_metadata, cu_seqlens, kwargs.get("attention_mask")
        )
        return (backend or self._select(call)).forward(**call)

    def decided_for(
        self,
        forward_metadata: Optional[VisionAttentionMetadata],
        cu_seqlens: Any,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[nn.Module]:
        """The backend an earlier layer of this shape chose for the same vision
        forward, or None when `forward` has to look the call up."""
        last_metadata, last_cu_seqlens, last_layer_shape, last_name = _last_choice
        if cu_seqlens is None and forward_metadata is not None:
            cu_seqlens = forward_metadata.cu_seqlens
        if (
            forward_metadata is not None
            and forward_metadata is last_metadata
            and cu_seqlens is last_cu_seqlens
            and self._layer_shape is last_layer_shape
            and attention_mask is None
        ):
            return self._backends[last_name]
        return None

    def _select(self, call: dict) -> nn.Module:
        global _last_choice
        if not self._measurable(call):
            return self._backends[self._incumbent]
        key = self._bucket_key(call)
        state = _STATES.get(key[0])
        if state is None:
            state = _STATES[key[0]] = _LayerShapeState()
            self._warm_up(key, call, state)
        if state.calls_per_forward is None:
            self._count(call, state)
        if key not in _DECISIONS and state.calls_per_forward is None:
            self._time_bucket(key, call, state)
        decision = _DECISIONS.get(key)
        if decision is None:
            decision = _DECISIONS[key] = _Decision(
                fallback=self._incumbent, best=self._incumbent
            )
            _disk_cache().record(pending=[key])
        name = decision.pick(state.calls_per_forward or 0)
        if state.calls_per_forward is not None and call["forward_metadata"] is not None:
            _last_choice = (
                call["forward_metadata"],
                call["cu_seqlens"],
                self._layer_shape,
                name,
            )
        return self._backends[name]

    def _count(self, call: dict, state: _LayerShapeState) -> None:
        """Counts the first forward's calls per cu_seqlens until a layer calls
        again. The fewest calls one cu_seqlens got bounds the calls a forward
        makes in any bucket from below: a bucket holds whole groups of layers
        sharing a cu_seqlens, as Qwen2.5-VL's window and full layers do."""
        if self._layer_id not in state.layers:
            state.layers.add(self._layer_id)
            group = id(call["cu_seqlens"])
            state.calls[group] = state.calls.get(group, 0) + 1
            return
        state.calls_per_forward = min(state.calls.values())
        _disk_cache().record(decisions=state.measured)
        state.measured.clear()

    def _measurable(self, call: dict) -> bool:
        q = call["q"]
        return (
            len(self._backends) > 1
            # Explicit offsets in a physical image batch can describe only
            # the valid rows. They cannot reuse a packed layout's decision.
            and not (call["bsz"] > 1 and call["seq_len"] > 1 and not _dense_batch(call))
            and q.dim() == 3
            and q.dtype in _HALF_DTYPES
            and call.get("attention_mask") is None
            and call.get("s_aux") is None
            and tuple(call.get("window_size", (-1, -1))) == (-1, -1)
            and not isinstance(call["cu_seqlens"], list)
            and not torch.cuda.is_current_stream_capturing()
            and not torch.compiler.is_compiling()
        )

    def _bucket_key(self, call: dict) -> tuple:
        """Fills in a host max_seqlen for the backends that would read one back."""
        q, metadata = call["q"], call["forward_metadata"]
        if metadata is not None:
            segments = metadata.cu_seqlens.numel() - 1
            max_seqlen = metadata.max_seqlen
            host_offsets = (
                metadata.actual_seq_lengths_cpu is not None
                and metadata.cu_seqlens is call["cu_seqlens"]
            )
        else:
            cu_seqlens = resolve_seqlens(
                call["cu_seqlens"], call["bsz"], call["seq_len"], device=q.device
            )
            segments = cu_seqlens.numel() - 1
            max_seqlen = resolve_precomputed_max_seqlen(
                cu_seqlens, call.get("max_seqlen")
            )
            call["max_seqlen"] = max_seqlen
            host_offsets = False
        tokens = q.shape[0]
        return (
            self._shape_of(call),
            _bucket(max_seqlen),
            _bucket(tokens),
            tokens == segments * max_seqlen,
            host_offsets,
        )

    def _shape_of(self, call: dict) -> tuple:
        q = call["q"]
        shape = (
            q.device,
            q.dtype,
            q.shape[1],
            q.shape[2],
            q.stride(0),
            call["k"].stride(0),
            call["v"].stride(0),
            call["softmax_scale"],
            self._incumbent,
            self._backend_names,
            self._flatten_batch,
            self._maskless_sdpa,
            _physical_batch(call, self._flatten_batch),
            _dense_batch(call),
            call["cu_seqlens"] is None,
            self._one_image_per_call,
        )
        self._layer_shape = _LAYER_SHAPES.setdefault(shape, shape)
        return self._layer_shape

    def _warm_up(self, key: tuple, call: dict, state: _LayerShapeState) -> None:
        """Times the representative layouts and the buckets met too late last
        run. Buckets decided on disk are not timed, but each kernel they chose
        runs once, so its own first-use compile happens now."""
        layer_shape, *_, host_offsets = key
        cached, pending = _disk_cache().load(layer_shape)
        # Keep rejected buckets in the warmup set so they are timed again.
        for bucket, decision in cached.items():
            if decision.best in self._backends and decision.fallback in self._backends:
                _DECISIONS[bucket] = decision
        buckets = {
            (
                layer_shape,
                _bucket(length),
                _bucket(length * segments),
                True,
                host_offsets,
            )
            for length, segments in _WARMUP_LAYOUTS
        }
        buckets.update(pending, cached)
        # the largest layout of each bucket, smallest bucket first
        for bucket in sorted(
            buckets, key=lambda bucket: (bucket[2], bucket[1], bucket[3])
        ):
            if not self._time_bucket(bucket, call, state):
                return

    def _time_bucket(self, bucket: tuple, call: dict, state: _LayerShapeState) -> bool:
        """Times ``bucket`` at its largest layout on synthetic inputs shaped like
        ``call``, or runs the kernels decided for it once; never on ``call``'s own
        tensors. False when memory ran out, which leaves the bucket undecided."""
        _, length_bucket, token_bucket, equal, host_offsets = bucket
        lengths = _layout(
            1 << length_bucket,
            1 << (token_bucket - length_bucket),
            equal=equal,
        )
        if lengths is None or not self._servable(call, lengths=lengths, equal=equal):
            return True
        if not _fits(
            call,
            lengths=lengths,
            flatten_batch=self._flatten_batch,
            maskless_sdpa=self._maskless_sdpa,
        ):
            logger.info(
                "vision attention auto: %s does not fit in free memory; "
                "skipping this layout",
                _describe(bucket),
            )
            return True
        try:
            synthetic = _synthetic_call(
                call,
                lengths=lengths,
                host_offsets=host_offsets,
                flatten_batch=self._flatten_batch,
            )
            decision = _DECISIONS.get(bucket)
            if decision is None:
                self._decide(bucket, synthetic, state)
                return True
            for name in {decision.fallback, decision.best} - {self._incumbent}:
                self._backends[name].forward(**synthetic)
        except _EdgeDoesNotFit:
            # leave the bucket pending without stopping warmup of other layouts
            return True
        except torch.OutOfMemoryError:
            logger.warning(
                "vision attention auto: out of memory at %s", _describe(bucket)
            )
            return False
        return True

    def _servable(self, call: dict, *, lengths: list[int], equal: bool) -> bool:
        """Whether a call this layer serves can have ``lengths``: offsets that
        come from the batch shape express only equal segments; fresh offsets
        in a physical batch are never measured; and a flatten_batch SDPA takes
        one image per call."""
        if not _physical_batch(call, self._flatten_batch) or len(lengths) == 1:
            return True
        return equal and _dense_batch(call) and not self._one_image_per_call

    def _decide(self, key: tuple, call: dict, state: _LayerShapeState) -> _Decision:
        """Kernels clearly faster at the call are tried fastest first at the
        bucket's extremes: ``best`` is the first no slower there, or a kernel
        within 5% of it at the call with a smaller worst ratio; ``fallback`` is
        chosen the same way among those with no compile to repay."""
        started = time.perf_counter()
        _note_lengths(call, state)
        at_call = self._measure(call, names=self._backends)
        reports = [at_call]
        edges: dict[str, list[Measurement]] = {}

        def points_of(name: str) -> list[Measurement]:
            if name not in edges:
                edges[name] = self._edges(key, call, state, name=name)
                reports.extend(edges[name])
            return [at_call, *edges[name]]

        def holds(name: str) -> bool:
            extremes = points_of(name)[1:]
            return len(extremes) == 2 and all(
                _no_slower_at(point, name, incumbent=self._incumbent)
                for point in extremes
            )

        def required(name: str) -> int:
            return _required_calls(points_of(name), name, incumbent=self._incumbent)

        ranked = _ranked_survivors(at_call, incumbent=self._incumbent)
        pick = functools.partial(
            _closest,
            ranked,
            at_call=at_call,
            points_of=points_of,
            incumbent=self._incumbent,
        )
        best = pick(accept=holds)
        required_calls = 0 if best is None else required(best)
        fallback = (
            best
            if required_calls == 0
            else pick(accept=lambda name: holds(name) and required(name) == 0)
        )
        decision = _Decision(
            fallback=fallback or self._incumbent,
            best=best or self._incumbent,
            required_calls=required_calls,
        )
        _DECISIONS[key] = decision
        state.measured[key] = decision
        logger.info(
            "vision attention auto: %s for %s, timed in %.2fs (%s)",
            _describe_decision(decision),
            _describe(key),
            time.perf_counter() - started,
            "; ".join(point.report() for point in reports),
        )
        return decision

    def _edges(
        self, key: tuple, call: dict, state: _LayerShapeState, *, name: str
    ) -> list[Measurement]:
        """``name`` against the incumbent at the bucket's extremes, stopping at
        the first where it is slower."""
        points = []
        for lengths in _edge_layouts(key, state.timed_lengths):
            if not _fits(
                call,
                lengths=lengths,
                flatten_batch=self._flatten_batch,
                maskless_sdpa=self._maskless_sdpa,
            ):
                raise _EdgeDoesNotFit
            edge = _synthetic_call(
                call,
                lengths=lengths,
                host_offsets=key[-1],
                flatten_batch=self._flatten_batch,
            )
            _note_lengths(edge, state)
            points.append(self._measure(edge, names=[self._incumbent, name]))
            del edge
            if not _no_slower_at(points[-1], name, incumbent=self._incumbent):
                break
        return points

    def _measure(self, call: dict, *, names: Iterable[str]) -> Measurement:
        return choose_fastest(
            incumbent=self._incumbent,
            runs={
                name: functools.partial(self._backends[name].forward, **call)
                for name in names
            },
            timer=time_round,
            agrees=functools.partial(outputs_agree, max_relative_l2=_MAX_RELATIVE_L2),
            min_relative_gain=_MIN_RELATIVE_GAIN,
        )


def _ranked_survivors(at_call: Measurement, *, incumbent: str) -> list[str]:
    """Kernels clearly faster than the incumbent at the call, fastest first."""
    baseline = at_call.timings.get(incumbent)
    if baseline is None:
        return []
    survivors = [
        name
        for name, timing in at_call.timings.items()
        if name != incumbent
        and replaces_incumbent(timing, baseline, _MIN_RELATIVE_GAIN)
    ]
    return sorted(
        survivors, key=lambda name: max(at_call.timings[name].ratios_to(baseline))
    )


def _closest(
    ranked: list[str],
    *,
    at_call: Measurement,
    points_of: Callable[[str], list[Measurement]],
    accept: Callable[[str], bool],
    incumbent: str,
) -> Optional[str]:
    """The first of ``ranked`` that ``accept``s, unless another it does not lead
    by ``_MIN_RELATIVE_GAIN`` at the call has a smaller worst ratio to the
    incumbent: a lead that small does not hold across a bucket."""
    leader = next((name for name in ranked if accept(name)), None)
    if leader is None:
        return None
    lead = at_call.timings[leader]
    close = [
        name
        for name in ranked
        if name == leader
        or (
            not replaces_incumbent(lead, at_call.timings[name], _MIN_RELATIVE_GAIN)
            and accept(name)
        )
    ]
    return min(
        close, key=lambda name: _worst_ratio(points_of(name), name, incumbent=incumbent)
    )


def _worst_ratio(points: list[Measurement], name: str, *, incumbent: str) -> float:
    return max(
        max(point.timings[name].ratios_to(point.timings[incumbent])) for point in points
    )


def _no_slower_at(point: Measurement, name: str, *, incumbent: str) -> bool:
    return (
        name in point.timings
        and incumbent in point.timings
        and no_slower(point.timings[name], point.timings[incumbent])
    )


def _required_calls(points: list[Measurement], name: str, *, incumbent: str) -> int:
    """Calls per forward in the bucket that repay what a new shape costs ``name``
    beyond the incumbent, at its smallest saving per call; ``points`` are the
    call, then the edges."""

    def new_shape_ms(point: Measurement, label: str) -> float:
        return point.first_ms[label] - point.timings[label].wall_ms

    extra_ms = max(
        (
            new_shape_ms(edge, name) - new_shape_ms(edge, incumbent)
            for edge in points[1:]
        ),
        default=0.0,
    )
    if extra_ms <= _NEW_SHAPE_NOISE_MS:
        return 0
    saving_ms = min(
        point.timings[incumbent].wall_ms - point.timings[name].wall_ms
        for point in points
    )
    return math.ceil(extra_ms / saving_ms) if saving_ms > 0 else _NEVER


def _layout(length: int, segments: int, *, equal: bool) -> Optional[list[int]]:
    """Segment lengths of a bucket's layout. A mixed one shortens the last
    segment, as images of different sizes packed together do, since some
    kernels (SDPA) batch equal segments and loop over mixed ones."""
    if equal:
        return [length] * segments
    if segments >= 2:
        return [length] * (segments - 1) + [length - 1]
    half = length // 2
    return [half + 1, half - 1] if half > 1 else None


def _edge_layouts(key: tuple, timed_lengths: set[int]) -> list[list[int]]:
    """Segment lengths at the bucket's two extremes: its shortest segments with
    the fewest tokens, then its longest with the most. Each takes a segment
    length no kernel has run yet, so a per-shape compile shows."""
    _, length_bucket, token_bucket, equal, _ = key
    if length_bucket < 2:
        return []
    shortest, longest = (1 << (length_bucket - 1)) + 1, 1 << length_bucket
    fewest, most = (1 << (token_bucket - 1)) + 1, 1 << token_bucket
    edges = []
    for lengths, segments_of in (
        (range(shortest, longest + 1), lambda length: -(-fewest // length)),
        (range(longest, shortest - 1, -1), lambda length: most // length),
    ):
        for length in itertools.islice(lengths, 64):
            layout = _layout(length, max(segments_of(length), 1), equal=equal)
            if (
                layout is not None
                and max(layout) not in timed_lengths
                and _bucket(max(layout)) == length_bucket
                and _bucket(sum(layout)) == token_bucket
                and layout not in edges
            ):
                edges.append(layout)
                break
    return edges


def _note_lengths(call: dict, state: _LayerShapeState) -> None:
    metadata = call["forward_metadata"]
    if metadata is not None:
        state.timed_lengths.add(metadata.max_seqlen)
    elif call.get("max_seqlen") is not None:
        state.timed_lengths.add(int(call["max_seqlen"]))


def _physical_batch(call: dict, flatten_batch: bool) -> bool:
    # Uniform offsets, implicit or cached, are bsz segments of seq_len in any layer.
    # An Idefics2 image can supply fresh offsets even for a batch of one.
    # Only cached offsets may use the dense FA2 path.
    return _dense_batch(call) or (
        call["seq_len"] > 1
        and not flatten_batch
        and call["cu_seqlens"].numel() == call["bsz"] + 1
    )


def _probe_shape(
    call: dict, lengths: list[int], flatten_batch: bool
) -> tuple[int, int]:
    tokens = sum(lengths)
    if call["seq_len"] == 1:
        return tokens, 1
    if _physical_batch(call, flatten_batch):
        return len(lengths), max(lengths)
    return 1, tokens


def _sdpa_mask_bytes(
    call: dict, lengths: list[int], *, flatten_batch: bool, maskless_sdpa: bool
) -> int:
    if call["cu_seqlens"] is None and call["forward_metadata"] is None:
        return 0
    bsz, seq_len = _probe_shape(call, lengths, flatten_batch)
    # Mirror VisionSdpaAttention._maskless_seq_lens for the synthetic offsets.
    if bsz == 1 and maskless_sdpa and (flatten_batch or len(lengths) == 1):
        return 0
    masks = 1 if flatten_batch else len(lengths)
    return masks * seq_len * seq_len


def _fits(
    call: dict, *, lengths: list[int], flatten_batch: bool, maskless_sdpa: bool
) -> bool:
    q = call["q"]
    tokens = sum(lengths)
    mask = _sdpa_mask_bytes(
        call, lengths, flatten_batch=flatten_batch, maskless_sdpa=maskless_sdpa
    )
    needed = _LAYOUT_MEMORY_COPIES * tokens * q.shape[1] * q.shape[2] * q.element_size()
    free, _ = torch.cuda.mem_get_info(q.device)
    idle = torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
    if needed + mask > free + idle:
        return False
    if not mask:
        return True
    # SDPA builds the mask on the host, within the worker's cgroup limit.
    try:
        return mask <= host_memory_headroom_bytes()
    except (OSError, RuntimeError):
        # A probe is optional. Skip it if its host allocation cannot be bounded.
        return False


def _describe(key: tuple) -> str:
    (_, dtype, heads, head_dim, *_), length, tokens, equal, host_offsets = key
    return (
        f"{heads}x{head_dim} {str(dtype).removeprefix('torch.')}, "
        f"segments <= {1 << length}, tokens <= {1 << tokens}, "
        f"{'equal' if equal else 'mixed'} segments"
        f"{', host offsets' if host_offsets else ''}"
    )


def _describe_decision(decision: _Decision) -> str:
    if decision.best == decision.fallback:
        return decision.best
    return (
        f"{decision.best} from {decision.required_calls} calls per forward, "
        f"else {decision.fallback}"
    )


def _synthetic_like(tensors: tuple[torch.Tensor, ...], tokens: int):
    """Random tensors of ``tokens`` rows with the strides of ``tensors``: views
    of one buffer where they share one, as q/k/v sliced from a qkv projection do."""
    first = tensors[0]
    generator = torch.Generator(device=first.device).manual_seed(0)
    row = first.stride(0)
    shared = all(
        t.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        and t.stride(0) == row
        for t in tensors
    )
    if shared:
        base = min(t.storage_offset() for t in tensors)
        span = max(
            t.storage_offset()
            - base
            + sum(
                (size - 1) * stride for size, stride in zip(t.shape[1:], t.stride()[1:])
            )
            + 1
            for t in tensors
        )
        if span <= row:
            buffer = torch.empty(tokens * row, dtype=first.dtype, device=first.device)
            buffer.normal_(generator=generator)
            return tuple(
                buffer.as_strided(
                    (tokens, *t.shape[1:]), t.stride(), t.storage_offset() - base
                )
                for t in tensors
            )
    return tuple(
        torch.empty_strided(
            (tokens, *t.shape[1:]), t.stride(), dtype=t.dtype, device=t.device
        ).normal_(generator=generator)
        for t in tensors
    )


def _dense_batch(call: dict) -> bool:
    # Cached offsets identify uniform InternVL tiles without a device sync.
    return call["seq_len"] > 1 and (
        call["cu_seqlens"] is None
        or call["cu_seqlens"]
        is _get_cu_seqlens_for_shape(
            call["bsz"], call["seq_len"], device=call["q"].device
        )
    )


def _synthetic_call(
    call: dict, *, lengths: list[int], host_offsets: bool, flatten_batch: bool = False
):
    q = call["q"]
    tokens, max_seqlen = sum(lengths), max(lengths)
    synthetic_q, synthetic_k, synthetic_v = _synthetic_like(
        (q, call["k"], call["v"]), tokens
    )
    ends = list(itertools.accumulate(lengths))
    bsz, seq_len = _probe_shape(call, lengths, flatten_batch)
    metadata = call["forward_metadata"]
    if _dense_batch(call):
        # A fresh offsets tensor would trigger FA2's padded Triton fallback.
        cu_seqlens = (
            None
            if call["cu_seqlens"] is None and metadata is None
            else _get_cu_seqlens_for_shape(bsz, seq_len, device=q.device)
        )
    else:
        cu_seqlens = torch.tensor([0, *ends], dtype=torch.int32, device=q.device)
    if metadata is not None:
        # the caller's own metadata type, which a caller-owned kernel reads
        metadata = type(metadata).for_layout(
            cu_seqlens,
            max_seqlen=max_seqlen,
            host_ends=ends if host_offsets else None,
        )
        cu_seqlens = metadata.cu_seqlens
    return {
        **call,
        "q": synthetic_q,
        "k": synthetic_k,
        "v": synthetic_v,
        "cu_seqlens": cu_seqlens,
        "bsz": bsz,
        "seq_len": seq_len,
        "forward_metadata": metadata,
        "max_seqlen": max_seqlen,
        "sequence_lengths": None,
        "output_ws": None,
        "cache_mask": False,
    }


# ============================ decisions on disk =============================


class _CacheFile(msgspec.Struct):
    stack: dict[str, str] = {}
    decisions: dict[str, _Decision] = {}
    # buckets first met after a first forward, to be timed on the next start
    pending: list[str] = []


def _layer_label(layer_shape: tuple) -> str:
    (
        _,
        dtype,
        heads,
        head_dim,
        q_stride,
        k_stride,
        v_stride,
        scale,
        incumbent,
        backends,
        flatten_batch,
        maskless_sdpa,
        physical,
        dense,
        implicit,
        one_image_per_call,
    ) = layer_shape
    return (
        f"{str(dtype).removeprefix('torch.')} {heads}x{head_dim} "
        f"strides {q_stride},{k_stride},{v_stride} scale {scale!r} {incumbent}"
        f" flatten={flatten_batch} maskless={maskless_sdpa} physical={physical}"
        f" dense={dense} implicit={implicit} backends {','.join(backends)}"
        f"{' single-image' if one_image_per_call else ''}"
    )


def _key_label(key: tuple) -> str:
    layer_shape, length, tokens, equal, host_offsets = key
    return (
        f"{_layer_label(layer_shape)}|{length}|{tokens}|{int(equal)}"
        f"|{int(host_offsets)}"
    )


def _key_from(label: str, layer_shape: tuple) -> Optional[tuple]:
    layer, *bucket = label.split("|")
    if layer != _layer_label(layer_shape) or len(bucket) != 4:
        return None
    length, tokens, equal, host_offsets = (int(part) for part in bucket)
    return (layer_shape, length, tokens, bool(equal), bool(host_offsets))


@functools.lru_cache(maxsize=1)
def _software_stack() -> dict[str, str]:
    """What a decision depends on besides the layer shape: a change to any of
    these can reorder the kernels."""
    import cuda.bindings.driver as cuda_driver

    import sglang

    _, driver = cuda_driver.cuDriverGetVersion()
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    stack = {
        "layout_version": "6",
        "gpu": properties.name,
        "sm": f"{properties.major}.{properties.minor}",
        "sms": str(properties.multi_processor_count),
        "driver": str(driver),
        "cuda": str(torch.version.cuda),
        "torch": str(torch.__version__),
        "cudnn": str(torch.backends.cudnn.version()),
        "sglang": sglang.__version__,
    }
    for package in ("flashinfer-python", "sglang-kernel", "nvidia-cutlass-dsl"):
        try:
            stack[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return stack


class _DiskCache:
    """The decisions file of this GPU and software stack, merged under a lock:
    the ranks of one server share it, and the first decision written for a
    bucket stays, so every rank reads the same one on the next start."""

    def __init__(self, path: Optional[str]):
        self._path = path

    def load(self, layer_shape: tuple) -> tuple[dict[tuple, _Decision], list[tuple]]:
        contents = self._read()
        decisions = {}
        for label, decision in contents.decisions.items():
            key = _key_from(label, layer_shape)
            if key is not None:
                decisions[key] = decision
        pending = [
            key
            for key in (_key_from(label, layer_shape) for label in contents.pending)
            if key is not None and key not in decisions
        ]
        return decisions, pending

    def record(
        self,
        *,
        decisions: Optional[dict[tuple, _Decision]] = None,
        pending: Iterable[tuple] = (),
    ) -> None:
        if self._path is None:
            return
        try:
            os.makedirs(os.path.dirname(self._path), exist_ok=True)
            with open(f"{self._path}.lock", "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                contents = self._read()
                merged = {
                    **{
                        _key_label(key): value
                        for key, value in (decisions or {}).items()
                    },
                    **contents.decisions,
                }
                waiting = set(contents.pending) | {_key_label(key) for key in pending}
                self._write(
                    _CacheFile(
                        stack=_software_stack(),
                        decisions=merged,
                        pending=sorted(waiting - merged.keys()),
                    )
                )
        except OSError as exc:
            logger.warning(
                "vision attention auto: cannot write %s (%s)", self._path, exc
            )

    def _read(self) -> _CacheFile:
        if self._path is None:
            return _CacheFile()
        try:
            with open(self._path, "rb") as file:
                contents = msgspec.json.decode(file.read(), type=_CacheFile)
        except FileNotFoundError:
            return _CacheFile()
        except (OSError, msgspec.DecodeError) as exc:
            logger.warning("vision attention auto: ignoring %s (%s)", self._path, exc)
            return _CacheFile()
        return contents if contents.stack == _software_stack() else _CacheFile()

    def _write(self, contents: _CacheFile) -> None:
        handle, temporary = tempfile.mkstemp(
            dir=os.path.dirname(self._path), suffix=".tmp"
        )
        with os.fdopen(handle, "wb") as file:
            file.write(msgspec.json.format(msgspec.json.encode(contents)))
        os.replace(temporary, self._path)


@functools.lru_cache(maxsize=1)
def _disk_cache() -> _DiskCache:
    directory = envs.SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR.get()
    if not directory:
        return _DiskCache(None)
    digest = hashlib.sha256(
        msgspec.json.encode(sorted(_software_stack().items()))
    ).hexdigest()[:16]
    return _DiskCache(os.path.join(os.path.expanduser(directory), f"{digest}.json"))
