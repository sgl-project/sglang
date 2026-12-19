"""Aux hidden states captured for Eagle3/DFlash draft models."""

from __future__ import annotations

from functools import partial
from typing import (
    TYPE_CHECKING,
    Collection,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Union,
)

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Two representations coexist: models migrated to AuxHiddenStatePacker pass one
# packed [tokens, K * hidden] tensor, the rest still pass a list of K tensors.
AuxHiddenStates = Union[torch.Tensor, List[torch.Tensor]]


class AuxHiddenStateConsumer(Protocol):
    """Consume borrowed residuals immediately, retaining only owned features."""

    capture_layers: Collection[int]

    def capture(self, layer_id: int, hidden: torch.Tensor) -> None: ...

    def finish(self, rows: int) -> None: ...


class ResidualCaptureLayout(msgspec.Struct, frozen=True):
    """Per-token features in the model's canonical order, before probe normalization.

    Shapes are [hidden] or [streams, hidden]; flattening preserves that order.
    Models must change feature_order when the meaning/order of streams changes.
    """

    token_shape: tuple[int, ...]
    dtype: torch.dtype
    feature_order: str = "row_major"

    def __post_init__(self):
        if (
            len(self.token_shape) not in (1, 2)
            or any(type(n) is not int or n <= 0 for n in self.token_shape)
            or not isinstance(self.dtype, torch.dtype)
            or not self.dtype.is_floating_point
            or not isinstance(self.feature_order, str)
            or not self.feature_order
        ):
            raise ValueError(
                "Residual capture requires positive feature dimensions, floating dtype and canonical order"
            )


def supports_residual_capture(model) -> bool:
    return bool(type(model).__dict__.get("supports_residual_capture", False))


def get_residual_capture_layout(
    model, layer_id: int, dtype: torch.dtype
) -> ResidualCaptureLayout:
    if "get_residual_capture_layout" in type(model).__dict__:
        return model.get_residual_capture_layout(layer_id, dtype)
    return ResidualCaptureLayout((model.config.hidden_size,), dtype)


def set_aux_hidden_state_consumer(model, consumer: AuxHiddenStateConsumer) -> None:
    if not supports_residual_capture(model):
        raise ValueError(f"{type(model).__name__} does not declare residual capture")
    model.model.aux_hidden_state_consumer = consumer


class AuxHiddenStateList(list):
    """Retain aux snapshots independently of storage reused by later layers."""

    def capture(self, hidden: torch.Tensor, *, owned: bool = False) -> None:
        """Copy borrowed storage, or adopt a value whose ownership is transferred.

        Views and reusable communication buffers are borrowed even when they
        are different tensor objects from the source.
        """
        self.append(hidden if owned else hidden.clone())


class ResidualCaptureHiddenStateList(AuxHiddenStateList):
    def __init__(
        self,
        iterable=(),
        *,
        capture_layers: Collection[int] = (),
        consumer: AuxHiddenStateConsumer,
    ):
        super().__init__(iterable)
        self.capture_layers = capture_layers
        self.consumer = consumer

    def layer_callback(self, layer_id: int):
        if layer_id in self.capture_layers or layer_id in self.consumer.capture_layers:
            return partial(self.capture_layer, layer_id)
        return None

    def _capture_consumer(
        self, layer_id: int, hidden: torch.Tensor, *, owned: bool = False
    ) -> None:
        self.consumer.capture(layer_id, hidden)

    def consumer_callback(self, layer_id: int):
        if layer_id in self.consumer.capture_layers:
            return partial(self._capture_consumer, layer_id)
        return None

    def capture_layer(
        self, layer_id: int, hidden: torch.Tensor, *, owned: bool = False
    ) -> None:
        if layer_id in self.consumer.capture_layers:
            self.consumer.capture(layer_id, hidden)
        if layer_id in self.capture_layers:
            self.capture(hidden, owned=owned)

    def finish(self, rows: int) -> None:
        self.consumer.finish(rows)


class AuxHiddenStatePacker:
    """Drop-in for the ``[]`` a model collects Eagle3/DFlash captures into.

    Each ``.append()`` writes into one preallocated ``[tokens, K * hidden]``
    buffer, avoiding the list path's transient ~2x HBM at ``torch.cat``.
    Assumes all captures share leading shape and feature size.

    ``for_batch`` writes into a decode graph runner's buffer when the batch
    carries one, so every graph size aliases it instead of pinning its own.
    """

    def __init__(self, num_captures: int, out: Optional[torch.Tensor] = None) -> None:
        self._num_captures = int(num_captures)
        self._buffer = out
        self._feature_size: Optional[int] = None
        self._idx = 0

    @classmethod
    def for_batch(
        cls, forward_batch: ForwardBatch, num_captures: int
    ) -> AuxHiddenStatePacker:
        return cls(num_captures, out=forward_batch.aux_hidden_states_buffer)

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
        feature_size = int(shape[-1])
        if self._feature_size is None:
            full = (*shape[:-1], feature_size * self._num_captures)
            if self._buffer.shape != full or self._buffer.dtype != dtype:
                raise ValueError(
                    f"aux hidden output buffer is {tuple(self._buffer.shape)} "
                    f"{self._buffer.dtype}, captures need {full} {dtype}"
                )
            self._feature_size = feature_size
        start = self._idx * self._feature_size
        self._idx += 1
        return self._buffer[..., start : start + self._feature_size]

    def append(self, hidden: torch.Tensor) -> None:
        self.slot(hidden).copy_(hidden)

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
