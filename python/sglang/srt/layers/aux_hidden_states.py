"""Aux hidden states captured for Eagle3/DFlash draft models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Union

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import (
        ForwardBatch,
        PPProxyTensors,
    )

# The pipeline-parallel proxy entry that carries a stage's DFLASH captures on
# to the next stage, packed in layer order.
PP_AUX_HIDDEN_STATES = "dspark_hidden_states"

# Two representations coexist: models migrated to AuxHiddenStatePacker pass one
# packed [tokens, K * hidden] tensor, the rest still pass a list of K tensors.
AuxHiddenStates = Union[torch.Tensor, List[torch.Tensor]]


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

    def captured(self) -> torch.Tensor:
        """The captures taken so far, packed; callers guard the empty case on
        ``len()``."""
        return self._buffer[..., : self._idx * self._feature_size]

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


class RelaysDFlashCaptures:
    """A DFLASH target whose pipeline stages relay their captures on to the
    last stage, where the draft runs: its decoder's forward adopts the relayed
    captures and sends its own on with them (``relays_dflash_captures``), and
    ``set_dflash_layers_to_capture`` records how wide the relayed ones are."""

    # Width of the captures this stage receives (``pp_relayed_aux_hidden_size``).
    pp_proxy_dspark_hidden_size = 0

    def get_pp_proxy_dspark_hidden_size(self) -> int:
        """Read by the graph runners to size the proxy input they capture with."""
        return self.pp_proxy_dspark_hidden_size


def relays_dflash_captures(forward):
    """Mark a decoder forward that adopts the captures of its earlier pipeline
    stages and relays its own on with them. A subclass that overrides the
    forward does not carry the mark."""
    forward.relays_dflash_captures = True
    return forward


def target_relays_dflash_captures(model) -> bool:
    """Whether ``model`` is a ``RelaysDFlashCaptures`` target whose decoder,
    ``model.model``, runs a forward that relays."""
    forward = getattr(type(getattr(model, "model", None)), "forward", None)
    return isinstance(model, RelaysDFlashCaptures) and getattr(
        forward, "relays_dflash_captures", False
    )


def adopt_pp_aux_hidden_states(
    aux_hidden_states: AuxHiddenStateAccumulator,
    pp_proxy_tensors: Optional[PPProxyTensors],
    hidden_size: Optional[int] = None,
) -> None:
    """Start a pipeline stage's captures with those its earlier stages relayed.

    ``hidden_size`` is the width of one capture, for a model whose stages hand
    on a stream of another width."""
    if pp_proxy_tensors is None or PP_AUX_HIDDEN_STATES not in pp_proxy_tensors.tensors:
        return
    if hidden_size is None:
        hidden_size = pp_proxy_tensors["hidden_states"].shape[-1]
    aux_hidden_states.extend(
        pp_proxy_tensors[PP_AUX_HIDDEN_STATES].split(hidden_size, dim=-1)
    )


def relay_pp_aux_hidden_states(
    proxy_tensors: PPProxyTensors, aux_hidden_states: AuxHiddenStateAccumulator
) -> PPProxyTensors:
    """Send a pipeline stage's captures on to the next stage with its output."""
    if not len(aux_hidden_states):
        return proxy_tensors
    if isinstance(aux_hidden_states, AuxHiddenStatePacker):
        # A slice of the packed buffer; the pipeline sends whole tensors.
        packed = aux_hidden_states.captured().contiguous()
    else:
        packed = pack_aux_hidden_states(aux_hidden_states)
    proxy_tensors.tensors[PP_AUX_HIDDEN_STATES] = packed
    return proxy_tensors


def pp_relayed_aux_hidden_size(
    hidden_size: int, layers_to_capture: Iterable[int], start_layer: int
) -> int:
    """Width of the captures a pipeline stage receives from its earlier stages:
    a layer captures its input, so those are the layers below ``start_layer``."""
    return hidden_size * sum(layer < start_layer for layer in layers_to_capture)
