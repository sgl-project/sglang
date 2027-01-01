# SPDX-License-Identifier: Apache-2.0
"""Choose a layer's attention backend by timing the candidates on its own tensors.

Which backend is fastest is not a property of the GPU alone. On sm12x no FA
kernel exists and cuDNN beats torch's flash path at head_dim 128 but loses to it
at head_dim 64 and long sequences; on Hopper the FA backend beats cuDNN. Nor do
synthetic timings settle it: the tensors here are non-contiguous views into a
packed QKV buffer and backends differ in how they take that, so the measurement
uses what the layer was actually handed, on its first forward large enough to be
worth deciding on.
"""

from __future__ import annotations

from weakref import WeakSet

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
    wrap_attention_impl_forward,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.attention.measured_choice import choose_fastest, time_round

logger = init_logger(__name__)

# Backends only separate on the calls that carry the runtime; tuning on a short
# text or audio stream picks the wrong winner for the long video one.
_MIN_TUNE_NUMEL = 4 << 20

_reported = False
_PENDING_IMPLS: WeakSet[AttentionImpl] = WeakSet()


def is_pending(impl: AttentionImpl) -> bool:
    """Whether ``impl`` still carries an unfired one-shot autotune wrapper."""
    if not _PENDING_IMPLS:
        return False
    try:
        return impl in _PENDING_IMPLS
    except TypeError:
        return False


def _candidates(layer) -> list[tuple[str, AttentionImpl, AttentionBackendEnum]]:
    from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend

    ctor_kwargs = layer._attn_impl_ctor_kwargs
    built: list[tuple[str, AttentionImpl, AttentionBackendEnum]] = []

    # Whether SDPA is allowed to reach for cuDNN is a backend choice of its own,
    # and on sm12x it is the only one there is.
    if layer.backend is AttentionBackendEnum.TORCH_SDPA:
        flipped = not ctor_kwargs.get("allow_cudnn_sdp", False)
        built.append(
            (
                f"torch_sdpa(cudnn={flipped})",
                type(layer.attn_impl)(**{**ctor_kwargs, "allow_cudnn_sdp": flipped}),
                layer.backend,
            )
        )

    for target in sorted(
        layer._supported_attention_backends or (), key=lambda backend: backend.name
    ):
        if target is layer.backend:
            continue
        try:
            backend_cls = get_attn_backend(
                layer.head_size,
                layer.dtype,
                supported_attention_backends=layer._supported_attention_backends,
                selected_attention_backend=target,
            )
            if backend_cls.get_enum() is not target:
                continue
            built.append(
                (target.name.lower(), backend_cls.get_impl_cls()(**ctor_kwargs), target)
            )
        except Exception as exc:
            logger.debug("attention autotune: %s unavailable (%s)", target, exc)
    return built


def _choose(layer, args, kwargs) -> tuple[AttentionImpl, AttentionBackendEnum] | None:
    """The fastest candidate that agrees with the incumbent, or None to keep it."""
    global _reported

    incumbent_label = f"{layer.backend.name.lower()} (current)"
    impls = {incumbent_label: (layer.attn_impl, layer.backend)}
    for label, candidate, enum in _candidates(layer):
        impls[label] = (candidate, enum)
    measurement = choose_fastest(
        incumbent=incumbent_label,
        runs={
            label: (lambda impl=impl: impl.forward(*args, **kwargs))
            for label, (impl, _) in impls.items()
        },
        timer=time_round,
    )
    for label, reason in measurement.rejected.items():
        logger.debug("attention autotune: %s %s", label, reason)

    say = logger.debug if _reported else logger.info
    _reported = True
    if measurement.winner == incumbent_label:
        say(
            "attention autotune: keeping %s (%s)",
            incumbent_label,
            measurement.report(),
        )
        return None
    say(
        "attention autotune: %s -> %s (%s)",
        incumbent_label,
        measurement.winner,
        measurement.report(),
    )
    return impls[measurement.winner]


def install(layer) -> None:
    """Tune this layer on its first forward worth measuring, then step aside."""
    impl = layer.attn_impl
    default_forward = impl.forward

    def tuning_forward(*args, **kwargs):
        query = args[0] if args else kwargs.get("query")
        if not isinstance(query, torch.Tensor) or query.numel() < _MIN_TUNE_NUMEL:
            return default_forward(*args, **kwargs)
        impl.forward = default_forward
        _PENDING_IMPLS.discard(impl)
        try:
            winner = _choose(layer, args, kwargs)
        except Exception as exc:
            logger.warning_once(
                f"attention autotune failed, keeping the default: {exc}"
            )
            return default_forward(*args, **kwargs)
        if winner is None:
            return default_forward(*args, **kwargs)
        impl_choice, backend_choice = winner
        layer.attn_impl = wrap_attention_impl_forward(impl_choice)
        layer.backend = backend_choice
        return layer.attn_impl.forward(*args, **kwargs)

    _PENDING_IMPLS.add(impl)
    impl.forward = tuning_forward
