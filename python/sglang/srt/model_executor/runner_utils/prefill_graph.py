"""Runner-owned prefill graph policy, independent of the attention backend."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _PrefillGraphState:
    full_graph: bool
    raw_num_tokens: int | None
    zero_padded_tail: bool
    raw_num_tokens_gpu: torch.Tensor | None = None
    row_indices_gpu: torch.Tensor | None = None
    pad_mask_gpu: torch.Tensor | None = None


_current: ContextVar[_PrefillGraphState | None] = ContextVar(
    "prefill_graph", default=None
)


def is_in_prefill_graph_scope() -> bool:
    """Whether the prefill runner owns this execution, regardless of graph backend."""
    # BCG/full prefill runs without torch.compile. Older supported PyTorch
    # builds cannot trace ContextVar.get(), including during decode/verify.
    if torch.compiler.is_compiling():
        return False
    return _current.get() is not None


def is_in_full_prefill_graph() -> bool:
    if torch.compiler.is_compiling():
        return False
    state = _current.get()
    return state is not None and state.full_graph


def get_prefill_raw_num_tokens() -> int | None:
    state = _current.get()
    return state.raw_num_tokens if state is not None else None


def get_prefill_raw_num_tokens_gpu() -> torch.Tensor | None:
    state = _current.get()
    return state.raw_num_tokens_gpu if state is not None else None


def get_prefill_row_indices_gpu() -> torch.Tensor | None:
    state = _current.get()
    return state.row_indices_gpu if state is not None else None


def get_prefill_pad_mask_gpu() -> torch.Tensor | None:
    state = _current.get()
    return state.pad_mask_gpu if state is not None else None


def should_zero_prefill_padding() -> bool:
    state = _current.get()
    return state is None or state.zero_padded_tail


@contextmanager
def prefill_graph_scope(
    *,
    full_graph: bool,
    raw_num_tokens: int | None = None,
    zero_padded_tail: bool = True,
    raw_num_tokens_gpu: torch.Tensor | None = None,
    row_indices_gpu: torch.Tensor | None = None,
    pad_mask_gpu: torch.Tensor | None = None,
):
    reset_token = _current.set(
        _PrefillGraphState(
            full_graph,
            raw_num_tokens,
            zero_padded_tail,
            raw_num_tokens_gpu,
            row_indices_gpu,
            pad_mask_gpu,
        )
    )
    try:
        yield
    finally:
        _current.reset(reset_token)
