"""The vision `auto` attention backend: for each shape bucket, the fastest kernel
this GPU runs, measured on the first call that needs it.

A kernel replaces the platform default only when it is at least 5% faster back to
back and no slower on the GPU. A bucket is one doubling of the longest segment and
one of the total tokens, and whether the segments are equal. The first call of a
layer shape also times a set of representative image, video and window layouts,
so a server's warmup request decides the common buckets before traffic arrives.
Decisions are shared by every layer of the same shape.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Optional

import torch
import torch.nn as nn

from sglang.srt.layers.attention.measured_choice import (
    choose_fastest,
    outputs_agree,
    time_round,
)
from sglang.srt.layers.attention.vision import (
    FLASHINFER_WORKSPACE_SIZE_BYTES,
    QKV_BACKEND_IMPL,
    VisionAttentionMetadata,
    VisionFlashInferAttention,
    prepare_flashinfer_cudnn_vision_attention_metadata,
    prepare_vision_attention_metadata,
    resolve_precomputed_max_seqlen,
    resolve_seqlens,
)

logger = logging.getLogger(__name__)

# (segment length, segments) timed at a layer shape's first call: one image of
# 256 to 16k patches, a few video frames, and windowed attention. Larger layouts
# are timed when they first occur, on the request's own tensors.
_WARMUP_LAYOUTS = (
    (256, 1),
    (1024, 1),
    (4096, 1),
    (16384, 1),
    (1024, 8),
    (4096, 4),
    (64, 64),
    (64, 256),
)
# bf16 kernels of the same attention differ by a few 1e-3 in relative L2.
_MAX_RELATIVE_L2 = 0.02
# Measured: the time ratio of two close kernels (fa3/fa4 on H200, fa4/cuDNN on
# B200) drifts by about 4% over minutes of load, so smaller gains are not real.
_MIN_RELATIVE_GAIN = 0.05

_HALF_DTYPES = (torch.float16, torch.bfloat16)

# bucket key -> backend name
_DECISIONS: dict[tuple, str] = {}
# layer shapes whose representative layouts were timed
_WARMED_UP: set[tuple] = set()
# one object per distinct layer shape, so a layer's shape compares by identity
_LAYER_SHAPES: dict[tuple, tuple] = {}
# (forward metadata, cu_seqlens, layer shape, backend name) of the last decided
# call: the other layers of the same vision forward reuse it without a lookup.
_last_choice: tuple = (None, None, None, None)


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
        output = self._inner.forward(
            q=q.contiguous(),
            k=k.contiguous(),
            v=v.contiguous(),
            cu_seqlens=None,
            bsz=bsz,
            seq_len=seq_len,
            softmax_scale=softmax_scale,
            forward_metadata=metadata,
        )
        self._inner.workspace_buffer = None
        return output


_IMPL = {**QKV_BACKEND_IMPL, "flashinfer_cudnn": _DenseFlashInferCudnn}


class VisionAutoAttention(nn.Module):
    """Runs, per shape bucket, the fastest of ``incumbent`` and the backends
    `candidate_backends` offers, timed on the first call of the bucket.

    Calls no other backend could take (masks, sinks, windows, CUDA graph
    capture, non-half dtypes) go to the incumbent untouched.
    """

    def __init__(self, *, incumbent: str, **ctor_kwargs):
        super().__init__()
        self._incumbent = incumbent
        self._layer_shape: Optional[tuple] = None
        self._backends: dict[str, nn.Module] = {
            incumbent: QKV_BACKEND_IMPL[incumbent](**ctor_kwargs)
        }
        for name in candidate_backends(
            incumbent=incumbent, head_dim=ctor_kwargs["head_dim"]
        ):
            try:
                self._backends[name] = _IMPL[name](**ctor_kwargs)
            except Exception as exc:
                logger.debug("vision attention auto: %s unavailable (%s)", name, exc)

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
        backend = self.decided_for(
            forward_metadata, cu_seqlens, kwargs.get("attention_mask")
        )
        if backend is None:
            kwargs = dict(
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
            return self._select(kwargs).forward(**kwargs)
        return backend.forward(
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

    def decided_for(
        self,
        forward_metadata: Optional[VisionAttentionMetadata],
        cu_seqlens: Any,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[nn.Module]:
        """The backend an earlier layer of this shape chose for the same vision
        forward, or None when `forward` has to look the call up."""
        last_metadata, last_cu_seqlens, last_layer_shape, last_name = _last_choice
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
        name = _DECISIONS.get(key)
        if name is None:
            self._warm_up(key, call)
            name = _DECISIONS.get(key) or self._decide(key, call)
        if call["forward_metadata"] is not None:
            _last_choice = (
                call["forward_metadata"],
                call["cu_seqlens"],
                self._layer_shape,
                name,
            )
        return self._backends[name]

    def _measurable(self, call: dict) -> bool:
        q = call["q"]
        return (
            len(self._backends) > 1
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
        )
        self._layer_shape = _LAYER_SHAPES.setdefault(shape, shape)
        return self._layer_shape

    def _decide(self, key: tuple, call: dict) -> str:
        started = time.perf_counter()
        runs = {
            name: functools.partial(backend.forward, **call)
            for name, backend in self._backends.items()
        }
        measurement = choose_fastest(
            incumbent=self._incumbent,
            runs=runs,
            timer=time_round,
            agrees=functools.partial(outputs_agree, max_relative_l2=_MAX_RELATIVE_L2),
            min_relative_gain=_MIN_RELATIVE_GAIN,
        )
        _DECISIONS[key] = measurement.winner
        logger.info(
            "vision attention auto: %s for %s, timed in %.2fs (%s)",
            measurement.winner,
            _describe(key),
            time.perf_counter() - started,
            measurement.report(),
        )
        return measurement.winner

    def _warm_up(self, key: tuple, call: dict) -> None:
        layer_shape, *_, host_offsets = key
        if layer_shape in _WARMED_UP:
            return
        _WARMED_UP.add(layer_shape)
        # Implicit equal segments (no cu_seqlens) have no layout to vary.
        if call["cu_seqlens"] is None or not isinstance(
            call["cu_seqlens"], torch.Tensor
        ):
            return
        for length, segments in _WARMUP_LAYOUTS:
            tokens = length * segments
            layout_key = (
                layer_shape,
                _bucket(length),
                _bucket(tokens),
                True,
                host_offsets,
            )
            if layout_key in _DECISIONS:
                continue
            try:
                self._decide(
                    layout_key,
                    _synthetic_call(
                        call,
                        length=length,
                        segments=segments,
                        host_offsets=host_offsets,
                    ),
                )
            except torch.OutOfMemoryError:
                logger.warning(
                    "vision attention auto: out of memory timing %dx%d; "
                    "larger layouts will be timed when they occur",
                    segments,
                    length,
                )
                return


def _describe(key: tuple) -> str:
    (_, dtype, heads, head_dim, *_), length, tokens, equal, host_offsets = key
    return (
        f"{heads}x{head_dim} {str(dtype).removeprefix('torch.')}, "
        f"segments <= {1 << length}, tokens <= {1 << tokens}, "
        f"{'equal' if equal else 'mixed'} segments"
        f"{', host offsets' if host_offsets else ''}"
    )


def _synthetic_like(tensors: tuple[torch.Tensor, ...], tokens: int):
    """Random tensors of ``tokens`` rows with the strides of ``tensors``: views
    of one buffer where they share one, as q/k/v sliced from a qkv projection do."""
    first = tensors[0]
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
            buffer.normal_()
            return tuple(
                buffer.as_strided(
                    (tokens, *t.shape[1:]), t.stride(), t.storage_offset() - base
                )
                for t in tensors
            )
    return tuple(
        torch.randn((tokens, *t.shape[1:]), dtype=t.dtype, device=t.device)
        for t in tensors
    )


def _synthetic_call(call: dict, *, length: int, segments: int, host_offsets: bool):
    q = call["q"]
    tokens = length * segments
    synthetic_q, synthetic_k, synthetic_v = _synthetic_like(
        (q, call["k"], call["v"]), tokens
    )
    cu_seqlens = torch.arange(0, tokens + 1, length, dtype=torch.int32, device=q.device)
    metadata = None
    if call["forward_metadata"] is not None:
        metadata = prepare_vision_attention_metadata(
            cu_seqlens,
            device=q.device,
            max_seqlen=length,
            actual_seq_lengths_cpu=(
                list(range(length, tokens + 1, length)) if host_offsets else None
            ),
        )
        cu_seqlens = metadata.cu_seqlens
    # the caller's own convention: one sequence of tokens, or tokens of length 1
    bsz, seq_len = (tokens, 1) if call["seq_len"] == 1 else (1, tokens)
    return {
        **call,
        "q": synthetic_q,
        "k": synthetic_k,
        "v": synthetic_v,
        "cu_seqlens": cu_seqlens,
        "bsz": bsz,
        "seq_len": seq_len,
        "forward_metadata": metadata,
        "max_seqlen": length,
        "sequence_lengths": None,
        "output_ws": None,
    }
