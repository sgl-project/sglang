# SPDX-License-Identifier: Apache-2.0
"""Shared decode-scoped gate for optional VAE fast paths."""

from contextlib import contextmanager
from contextvars import ContextVar
from weakref import WeakKeyDictionary

import torch.nn as nn

from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows

# Decode can also run on a streaming worker. Missing scope must be exact.
_allow_approximate = ContextVar("vae_allow_approximate", default=False)


def approximate_decode_enabled() -> bool:
    return _allow_approximate.get()


@contextmanager
def use_vae_decode_quality(vae: nn.Module, quality: str):
    high = quality_allows(quality, "high")
    token = _allow_approximate.set(high)
    try:
        with use_vae_fast_path(vae, quality_allows(quality, "lossless"), high=high):
            yield
    finally:
        _allow_approximate.reset(token)


class VaeFastPathGate:
    """Mutable flag shared by the wrappers installed on one VAE."""

    __slots__ = ("enabled", "high", "_gn_stats")

    def __init__(self) -> None:
        self.enabled = False
        self.high = False
        self._gn_stats = None

    def set_gn_stats(self, tensor, stats) -> None:
        version = None if tensor.is_inference() else tensor._version
        self._gn_stats = (tensor, version, stats)

    def pop_gn_stats(self, tensor):
        entry = self._gn_stats
        self._gn_stats = None
        if entry is None or entry[0] is not tensor:
            return None
        saved_version = entry[1]
        if saved_version is not None and (
            tensor.is_inference() or tensor._version != saved_version
        ):
            return None
        return entry[2]

    def clear_gn_stats(self) -> None:
        self._gn_stats = None


_VAE_FAST_PATH_GATES: WeakKeyDictionary[nn.Module, VaeFastPathGate] = (
    WeakKeyDictionary()
)


def register_vae_fast_path_gate(vae: nn.Module, gate: VaeFastPathGate) -> None:
    _VAE_FAST_PATH_GATES[vae] = gate


def vae_fast_path_state(vae: nn.Module) -> tuple[bool, bool]:
    """Return the active ``(enabled, high)`` fast-path state for ``vae``."""
    gate = _VAE_FAST_PATH_GATES.get(vae)
    if gate is None:
        return (False, False)
    return (gate.enabled, gate.high)


@contextmanager
def use_vae_fast_path(vae: nn.Module, enabled: bool, *, high: bool = False):
    """Enable an installed VAE fast path for one decode and always reset it."""
    gate = _VAE_FAST_PATH_GATES.get(vae)
    if gate is None:
        yield
        return

    previous_enabled, previous_high = gate.enabled, gate.high
    gate.clear_gn_stats()
    gate.enabled, gate.high = enabled, enabled and high
    try:
        yield
    finally:
        gate.clear_gn_stats()
        gate.enabled, gate.high = previous_enabled, previous_high
