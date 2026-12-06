"""Compact Mamba/GDN state payloads while keeping their logical sizes visible.

Simulation never reads recurrent-state payloads, so ``MambaPool`` allocates every
state with its per-slot dims collapsed to 1. Each compacted tensor carries its
logical per-slot shape, which the sizing paths that must match a real run read
instead of the physical tensor: the device pool byte count (HiCache budget split)
and the host pool bytes per slot (host slot count and transfer estimates).
"""

import dataclasses
import math

import torch
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.sglang.mem_pool_host import (
    C_GenericHostKVCacheSubclassHook,
)
from sglang_simulator.utils import get_logger

logger = get_logger("sgl_simulator")

# Per-slot logical shape of a compacted state tensor, i.e. shape[2:] before
# compaction for [layer, slot, ...] tensors.
_LOGICAL_SHAPE_ATTR = "_sglang_simulator_logical_state_shape"


def _logical_shape(tensor: torch.Tensor):
    # Untagged tensors (pools not built by the hooked MambaPool) have no logical shape.
    return getattr(tensor, _LOGICAL_SHAPE_ATTR, None)


def _tag(*, tensor: torch.Tensor, logical_shape) -> None:
    setattr(tensor, _LOGICAL_SHAPE_ATTR, tuple(int(dim) for dim in logical_shape))


def _logical_nbytes(tensor: torch.Tensor) -> int:
    """Bytes the tensor would hold in a real run."""
    logical_shape = _logical_shape(tensor)
    if logical_shape is None:
        return tensor.numel() * tensor.element_size()
    prefix = tensor.shape[: tensor.ndim - len(logical_shape)]
    return math.prod(prefix) * math.prod(logical_shape) * tensor.element_size()


def _logical_slot_numel(tensor: torch.Tensor) -> int:
    """Elements per [layer, slot] entry the tensor would hold in a real run."""
    logical_shape = _logical_shape(tensor)
    if logical_shape is None:
        return math.prod(tensor.shape[2:])
    return math.prod(logical_shape)


def _compact_conv_shape(*, conv_shape, window_len: int) -> tuple:
    """Keep the conv sliding-window axis, which pool layout detection reads."""
    return tuple(dim if dim == window_len else 1 for dim in conv_shape)


def _compact_cache_params(cache_params):
    shape = cache_params.shape
    window_len = shape.conv_kernel - 1
    compact_shape = dataclasses.replace(
        shape,
        conv=[
            _compact_conv_shape(conv_shape=conv, window_len=window_len)
            for conv in shape.conv
        ],
        temporal=tuple(1 for _ in shape.temporal),
    )
    return dataclasses.replace(cache_params, shape=compact_shape)


def _tag_state(*, state, cache_params, is_speculative: bool) -> None:
    shape = cache_params.shape
    for conv, logical_conv in zip(state.conv, shape.conv, strict=True):
        _tag(tensor=conv, logical_shape=logical_conv)
    _tag(tensor=state.temporal, logical_shape=shape.temporal)
    if is_speculative and state.intermediate_ssm is not None:
        _tag(tensor=state.intermediate_ssm, logical_shape=shape.temporal)


class C_MambaPoolHook(BaseHook):
    HOOK_CLASS_NAME = "MambaPool"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.memory_pool"

    @classmethod
    def hook(cls, target):
        original_init = target.__init__

        def wrapped_init(self, *args, cache_params, **kwargs):
            original_init(
                self, *args, cache_params=_compact_cache_params(cache_params), **kwargs
            )
            _tag_state(
                state=self.mamba_cache,
                cache_params=cache_params,
                is_speculative=isinstance(self.mamba_cache, target.SpeculativeState),
            )
            logger.info(
                "Simulated Mamba state: %d slots, %.2f GB logical (payload compacted).",
                self.size,
                self.get_kv_size_bytes() / (1 << 30),
            )

        def get_kv_size_bytes(self):
            state = self.mamba_cache
            return sum(
                _logical_nbytes(tensor)
                for field in dataclasses.fields(state)
                for value in [getattr(state, field.name)]
                if value is not None
                for tensor in (value if isinstance(value, list) else [value])
            )

        target.__init__ = wrapped_init
        target.get_kv_size_bytes = get_kv_size_bytes


class C_MambaPoolHostHook(BaseHook):
    HOOK_CLASS_NAME = "MambaPoolHost"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.pool_host.mamba"
    REQUIRED = False

    @classmethod
    def hook(cls, target):
        # Class hooks stop at the first match, so apply the generic host-pool
        # hook (meta payloads, simulated transfers) that this one shadows.
        C_GenericHostKVCacheSubclassHook.hook(target)
        original_get_size_per_token = target.get_size_per_token

        def get_size_per_token(self):
            buffer_info = self.buffer_info
            if _logical_shape(buffer_info.temporal) is None:
                return original_get_size_per_token(self)
            conv_size = sum(
                _logical_slot_numel(conv) * conv.element_size()
                for conv in buffer_info.conv
            )
            temporal_size = (
                _logical_slot_numel(buffer_info.temporal)
                * buffer_info.temporal.element_size()
            )
            side_size = sum(
                state[0].numel() * state.element_size()
                for state in self.slot_state_device_tensors
            )
            return (conv_size + temporal_size) * self.num_mamba_layers + side_size

        target.get_size_per_token = get_size_per_token
