"""Runner-owned prefill graph policy, independent of the attention backend."""

import functools
import logging
from collections.abc import Hashable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PrefillGraphState:
    full_graph: bool
    raw_num_tokens: int | None
    zero_padded_tail: bool
    # Smallest real token count that can replay the bucket being captured.
    min_replay_num_tokens: int | None = None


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


def get_prefill_graph_min_replay_num_tokens() -> int | None:
    """Smallest real token count that can replay the prefill graph being captured.

    None outside capture and for full prefill graphs, whose attention is
    captured together with the model.
    """
    state = _current.get()
    return state.min_replay_num_tokens if state is not None else None


def should_zero_prefill_padding() -> bool:
    state = _current.get()
    return state is None or state.zero_padded_tail


@contextmanager
def prefill_graph_scope(
    *,
    full_graph: bool,
    raw_num_tokens: int | None = None,
    zero_padded_tail: bool = True,
    min_replay_num_tokens: int | None = None,
):
    reset_token = _current.set(
        _PrefillGraphState(
            full_graph, raw_num_tokens, zero_padded_tail, min_replay_num_tokens
        )
    )
    try:
        yield
    finally:
        _current.reset(reset_token)


class PrefillAttentionState(msgspec.Struct, frozen=True):
    """ForwardBatch fields an eager attention break reads at replay.

    Model code writes them before each attention call, but that code is inside
    the captured segments and does not rerun at replay. Every replay starts from
    the defaults: ``load_batch`` builds a new ForwardBatch for it.
    """

    mha_one_shot: bool | None = None
    mha_return_lse: bool | None = None
    attn_attend_prefix_cache: bool | None = None

    @classmethod
    def of(cls, forward_batch: "ForwardBatch") -> "PrefillAttentionState":
        return cls(
            mha_one_shot=forward_batch.mha_one_shot,
            mha_return_lse=forward_batch.mha_return_lse,
            attn_attend_prefix_cache=forward_batch.attn_attend_prefix_cache,
        )

    def apply(self, forward_batch: "ForwardBatch") -> None:
        forward_batch.mha_one_shot = self.mha_one_shot
        forward_batch.mha_return_lse = self.mha_return_lse
        forward_batch.set_attn_attend_prefix_cache(self.attn_attend_prefix_cache)


_DEFAULT_STATE = PrefillAttentionState()


def _describe_layer(layer: object) -> str:
    layer_id = getattr(layer, "layer_id", None)
    name = type(layer).__name__
    return name if layer_id is None else f"{name} {layer_id}"


class PrefillAttentionBreaks(msgspec.Struct):
    """The state at each eager attention break one prefill graph's capture
    registered, per layer in registration order.

    A replay runs a layer's breaks in that order, so its k-th break restores the
    k-th state, including a layer that breaks more than once in different states.
    """

    states: dict[object, list[PrefillAttentionState]] = {}
    # Breaks across all layers, so a replay checks that it ran them all without
    # walking the layers.
    num_breaks: int = 0

    def __post_init__(self) -> None:
        self.num_breaks = sum(
            len(layer_states) for layer_states in self.states.values()
        )

    def note(self, layer: object, state: PrefillAttentionState) -> None:
        self.states.setdefault(layer, []).append(state)
        self.num_breaks += 1

    def needs_restore(self) -> bool:
        """Whether a replay must write any field. A graph whose breaks all saw
        the defaults needs nothing, since every replay starts from them."""
        return any(
            state != _DEFAULT_STATE
            for layer_states in self.states.values()
            for state in layer_states
        )


class _PrefillAttentionReplay:
    """Restores, at each attention break of one graph replay, the state the
    capture recorded for that break."""

    def __init__(self, breaks: PrefillAttentionBreaks, graph: object) -> None:
        self._breaks = breaks
        self._graph = graph
        self._next: dict[object, int] = {}
        self._restored = 0

    def restore(self, layer: object, forward_batch: "ForwardBatch") -> None:
        states = self._breaks.states.get(layer)
        if states is None:
            # The capture registered no break for this layer: its attention
            # body runs inside another break (``run_eager``), which reads the
            # state as the replay left it.
            return
        index = self._next.get(layer, 0)
        if index == len(states):
            raise RuntimeError(
                f"Prefill graph replay of {self._graph} reached attention break "
                f"{index + 1} of {_describe_layer(layer)}, but its capture "
                f"registered {len(states)}. A replay must run exactly the "
                "captured breaks; an attention body that runs inside another "
                "break must belong to a layer without breaks of its own."
            )
        self._next[layer] = index + 1
        self._restored += 1
        state = states[index]
        if state != PrefillAttentionState.of(forward_batch):
            state.apply(forward_batch)

    def check_complete(self) -> None:
        # No layer can run more breaks than it registered, so equal totals mean
        # every layer ran all of its breaks.
        if self._restored == self._breaks.num_breaks:
            return
        missed = [
            f"{_describe_layer(layer)}: {self._next.get(layer, 0)} of {len(states)}"
            for layer, states in self._breaks.states.items()
            if self._next.get(layer, 0) != len(states)
        ]
        if missed:
            raise RuntimeError(
                f"Prefill graph replay of {self._graph} did not run every "
                "attention break its capture registered, so their attention "
                f"state was never restored ({', '.join(missed)})."
            )


_recorded_breaks: ContextVar[PrefillAttentionBreaks | None] = ContextVar(
    "recorded_prefill_attention_breaks", default=None
)
_replay: ContextVar[_PrefillAttentionReplay | None] = ContextVar(
    "prefill_attention_replay", default=None
)


@contextmanager
def record_prefill_attention_breaks() -> Iterator[PrefillAttentionBreaks]:
    """Record the attention breaks of one prefill graph's capture."""
    breaks = PrefillAttentionBreaks()
    reset_token = _recorded_breaks.set(breaks)
    try:
        yield breaks
    finally:
        _recorded_breaks.reset(reset_token)


@contextmanager
def replay_prefill_attention_breaks(
    breaks: PrefillAttentionBreaks, graph: object
) -> Iterator[None]:
    """Let each attention break of one replay of ``graph`` restore its captured
    state, and check on exit that every captured break ran."""
    replay = _PrefillAttentionReplay(breaks, graph)
    reset_token = _replay.set(replay)
    try:
        yield
    finally:
        _replay.reset(reset_token)
    replay.check_complete()


_GraphKey = TypeVar("_GraphKey", bound=Hashable)


def restoring_prefill_attention_breaks(
    captured: Mapping[_GraphKey, PrefillAttentionBreaks],
) -> dict[_GraphKey, PrefillAttentionBreaks]:
    """The captured graphs whose replay must restore attention state. A graph
    whose breaks all saw the defaults replays without the restore."""
    return {key: breaks for key, breaks in captured.items() if breaks.needs_restore()}


def captured_mha_companion_layers(
    captured: Mapping[_GraphKey, PrefillAttentionBreaks],
    mha_companion_layers: Sequence[object | None],
) -> list[object]:
    """The MHA companion layers that any captured graph registered a break for."""
    return [
        layer
        for layer in mha_companion_layers
        if layer is not None
        and any(layer in breaks.states for breaks in captured.values())
    ]


def prefill_attention_replay_scope(
    restoring: Mapping[_GraphKey, PrefillAttentionBreaks], graph: _GraphKey
) -> AbstractContextManager[None]:
    """The scope one replay of ``graph`` runs in: restoring its captured
    attention state at each break if ``graph`` is among the ``restoring``
    graphs, and nothing otherwise. Full graphs record no breaks, so they
    always replay without the restore."""
    breaks = restoring.get(graph) if restoring else None
    if breaks is None:
        return nullcontext()
    return replay_prefill_attention_breaks(breaks, graph)


@functools.cache
def _warn_unrecorded_attention_break() -> None:
    logger.warning(
        "A breakable graph captured an eager attention break outside a prefill "
        "graph capture that records it; its replay will not restore the "
        "attention fields (mha_one_shot, mha_return_lse, "
        "attn_attend_prefix_cache) that the skipped model code set."
    )


def note_prefill_attention_break(layer: object, forward_batch: "ForwardBatch") -> None:
    """Capture side: runs when a breakable capture registers the layer's eager
    attention break, so it sees each break the replay will run, once."""
    breaks = _recorded_breaks.get()
    if breaks is None:
        _warn_unrecorded_attention_break()
        return
    breaks.note(layer, PrefillAttentionState.of(forward_batch))


def restore_prefill_attention_state(
    layer: object, forward_batch: "ForwardBatch"
) -> None:
    """Replay side: runs first in the eager break body, which a replay reruns."""
    replay = _replay.get()
    if replay is not None:
        replay.restore(layer, forward_batch)
