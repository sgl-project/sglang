"""Aux hidden states captured for Eagle3/DFlash draft models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Union

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Two representations coexist: models migrated to AuxHiddenStatePacker pass one
# packed [tokens, K * hidden] tensor, the rest still pass a list of K tensors.
AuxHiddenStates = Union[torch.Tensor, List[torch.Tensor]]

# PyTorch disables vectorized loads/stores in its elementwise CUDA copy kernel
# when the destination is a non-contiguous 2D column slice (e.g. BF16
# ``[tokens, hidden]`` inside ``[tokens, K * hidden]``). Reinterpreting aligned
# same-dtype CUDA slices as wider 16B/8B elements restores full HBM bandwidth
# while preserving bit-exactness.
_WIDE_COPY_DTYPES = (torch.complex128, torch.int64)


def _select_wide_dtype(
    buffer: torch.Tensor, feature_size: int
) -> Optional[torch.dtype]:
    if (
        torch.compiler.is_compiling()
        or not buffer.is_cuda
        or buffer.ndim == 0
        or buffer.numel() == 0
        or buffer.stride(-1) != 1
    ):
        return None
    elem_size = buffer.element_size()
    for wide_dtype in _WIDE_COPY_DTYPES:
        wide_size = wide_dtype.itemsize
        if wide_size <= elem_size or wide_size % elem_size != 0:
            continue
        ratio = wide_size // elem_size
        if (
            feature_size % ratio == 0
            and buffer.shape[-1] % ratio == 0
            and buffer.storage_offset() % ratio == 0
            and buffer.data_ptr() % wide_size == 0
            and all(stride % ratio == 0 for stride in buffer.stride()[:-1])
        ):
            return wide_dtype
    return None


def _can_view_as_wide(tensor: torch.Tensor, wide_dtype: torch.dtype) -> bool:
    wide_size = wide_dtype.itemsize
    ratio = wide_size // tensor.element_size()
    if tensor.is_contiguous():
        return (
            tensor.shape[-1] % ratio == 0
            and tensor.storage_offset() % ratio == 0
            and tensor.data_ptr() % wide_size == 0
        )
    return (
        tensor.ndim > 0
        and tensor.stride(-1) == 1
        and tensor.shape[-1] % ratio == 0
        and tensor.storage_offset() % ratio == 0
        and tensor.data_ptr() % wide_size == 0
        and all(stride % ratio == 0 for stride in tensor.stride()[:-1])
    )


class AuxHiddenStateList(list):
    """Retain aux snapshots independently of storage reused by later layers."""

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Copy borrowed storage, or adopt a value whose ownership is transferred.

        Views and reusable communication buffers are borrowed even when they
        are different tensor objects from the source.
        """
        self.append(hidden if owned else hidden.clone())


class AuxHiddenStatePacker:
    """Drop-in for the ``[]`` a model collects Eagle3/DFlash captures into.

    Each ``.append()`` writes into one preallocated ``[tokens, K * hidden]``
    buffer, avoiding the list path's transient ~2x HBM at ``torch.cat``.
    Assumes all captures share leading shape and feature size.

    ``for_batch`` writes into a graph runner's shared buffer when the batch
    carries one, so every graph size aliases it instead of pinning its own.
    """

    def __init__(self, num_captures: int, out: Optional[torch.Tensor] = None) -> None:
        self._num_captures = int(num_captures)
        self._buffer = out
        self._feature_size: Optional[int] = None
        self._idx = 0
        self._wide_dtype: Optional[torch.dtype] = None
        self._wide_buffer: Optional[torch.Tensor] = None
        self._wide_feature_size: int = 0

    @classmethod
    def for_batch(
        cls, forward_batch: ForwardBatch, num_captures: int
    ) -> AuxHiddenStatePacker:
        return cls(num_captures, out=forward_batch.aux_hidden_states_buffer)

    def _init_layout(self, shape: Sequence[int], dtype: torch.dtype) -> None:
        feature_size = int(shape[-1])
        full = (*shape[:-1], feature_size * self._num_captures)
        if self._buffer.shape != full or self._buffer.dtype != dtype:
            raise ValueError(
                f"aux hidden output buffer is {tuple(self._buffer.shape)} "
                f"{self._buffer.dtype}, captures need {full} {dtype}"
            )
        self._feature_size = feature_size
        wide_dtype = _select_wide_dtype(self._buffer, feature_size)
        if wide_dtype is not None:
            ratio = wide_dtype.itemsize // self._buffer.element_size()
            self._wide_dtype = wide_dtype
            self._wide_buffer = self._buffer.view(wide_dtype)
            self._wide_feature_size = feature_size // ratio

    def slot(self, like: torch.Tensor) -> torch.Tensor:
        """Take the next capture's view of the packed buffer, shaped like ``like``,
        for a producer that writes it in place."""
        if self._buffer is None:
            self._buffer = like.new_empty(
                (*like.shape[:-1], int(like.shape[-1]) * self._num_captures)
            )
        return self.slot_of(like.shape, like.dtype)

    def slot_of(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        """``slot`` for a capture of ``shape`` and ``dtype``; needs the ``out``
        buffer, for a producer that has no tensor of the capture's dtype."""
        if self._feature_size is None:
            self._init_layout(shape, dtype)
        start = self._idx * self._feature_size
        self._idx += 1
        return self._buffer[..., start : start + self._feature_size]

    def append(self, hidden: torch.Tensor) -> None:
        if self._buffer is None:
            self._buffer = hidden.new_empty(
                (*hidden.shape[:-1], int(hidden.shape[-1]) * self._num_captures)
            )
        if self._feature_size is None:
            self._init_layout(hidden.shape, hidden.dtype)
        idx = self._idx
        self._idx = idx + 1
        wide_buffer = self._wide_buffer
        if (
            wide_buffer is not None
            and hidden.is_cuda
            and hidden.dtype == self._buffer.dtype
            and _can_view_as_wide(hidden, self._wide_dtype)
        ):
            wstart = idx * self._wide_feature_size
            wide_buffer[..., wstart : wstart + self._wide_feature_size].copy_(
                hidden.view(self._wide_dtype)
            )
            return
        start = idx * self._feature_size
        self._buffer[..., start : start + self._feature_size].copy_(hidden)

    def extend(self, hiddens: Iterable[torch.Tensor]) -> None:
        for hidden in hiddens:
            self.append(hidden)

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Write directly to the final packed buffer, without an intermediate copy."""
        self.append(hidden)

    def __len__(self) -> int:
        return self._idx

    def finalize(self) -> torch.Tensor:
        """Return the packed buffer; callers guard the empty case on ``len()``."""
        if self._feature_size is None or self._idx != self._num_captures:
            raise RuntimeError(
                f"captured {self._idx} of {self._num_captures} aux hidden states"
            )
        return self._buffer


# Both collectors accept borrowed values through capture; storage belongs to aux.
AuxHiddenStateAccumulator = Union[AuxHiddenStateList, AuxHiddenStatePacker]


def pack_aux_hidden_states(aux_hidden_states: AuxHiddenStates) -> torch.Tensor:
    if isinstance(aux_hidden_states, torch.Tensor):
        return aux_hidden_states
    if len(aux_hidden_states) == 1:
        return aux_hidden_states[0]
    return torch.cat(aux_hidden_states, dim=-1)
