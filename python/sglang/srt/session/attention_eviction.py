"""Private streaming history with independent attention and recurrent cursors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.req_types import MultimodalInputs


@dataclass(frozen=True)
class EvictionRequest:
    """One admitted append; attention truncation runs only after commit."""

    input_ids: tuple[int, ...]
    positions: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    previous_committed_len: int
    physical_start: int
    evict_to: Optional[int]
    keep_first_token_ids: frozenset[int] = frozenset()
    prefill_only: bool = False
    _next_position: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_next_position", max(max(axis) for axis in self.positions) + 1
        )

    def position_slice(self, start: int, length: int) -> list[list[int]]:
        """Return explicit prompt positions and scalar positions for generated text."""
        if start < 0 or length < 0:
            raise ValueError("Position slices must have nonnegative bounds.")
        prompt_len = len(self.input_ids)
        stop = start + length
        prefix_stop = min(stop, prompt_len)
        prefix_axes = []
        for axis in self.positions:
            if start < prefix_stop:
                # check endpoint so malformed prompt axes fail loudly
                axis[prefix_stop - 1]
            prefix_axes.append(list(axis[start:prefix_stop]))
        if stop <= prompt_len:
            return prefix_axes
        tail_start = max(start, prompt_len)
        generated = list(
            range(
                self._next_position + tail_start - prompt_len,
                self._next_position + stop - prompt_len,
            )
        )
        return [prefix + generated for prefix in prefix_axes]

    def validate_input(
        self,
        input_ids: Sequence[int],
        multimodal_inputs: Optional[MultimodalInputs],
    ) -> None:
        """Reject unresolved or split media before this append can execute."""
        if len(input_ids) != len(self.input_ids):
            raise ValueError("Token padding changed the explicit MRoPE input length.")
        if self.evict_to is None or multimodal_inputs is None:
            return
        for item in multimodal_inputs.mm_items:
            if not item.offsets:
                raise ValueError("Eviction requires explicit multimodal token offsets.")
            if any(
                type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end < len(input_ids)
                for start, end in item.offsets
            ):
                raise ValueError("Multimodal token offsets are outside this request.")
            retained = all(end < self.evict_to for _, end in item.offsets)
            evicted = all(start >= self.evict_to for start, _ in item.offsets)
            if not (retained or evicted):
                raise ValueError("Attention eviction cannot split a multimodal item.")

    def validate_positions(
        self,
        *,
        max_position_embeddings: int,
        max_new_tokens: int,
        spec_verify_margin: int = 0,
    ) -> None:
        """Bound prompt, decode, and verify positions to the model's RoPE table."""
        if max_position_embeddings <= 0:
            return
        extra = max_new_tokens + spec_verify_margin if max_new_tokens > 0 else 0
        max_position = self._next_position - 1 + extra
        if max_position >= max_position_embeddings:
            raise ValueError(
                f"Explicit MRoPE positions with max_new_tokens={max_new_tokens} "
                f"(verify margin {spec_verify_margin}) reach position {max_position}, "
                f"exceeding RoPE limit {max_position_embeddings - 1}."
            )


@dataclass
class AttentionEvictionState:
    """Resident token metadata; physical history remains in the recurrent state."""

    input_ids: tuple[int, ...] = ()
    positions: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] = ((), (), ())
    committed_len: int = 0
    physical_tokens: int = 0
    failed: bool = False
    _active: Optional[EvictionRequest] = field(default=None, repr=False)

    def prepare(
        self,
        input_ids: Sequence[int],
        positions: Optional[Sequence[Sequence[int]]],
        *,
        evict_to: Optional[int],
        keep_first_token_ids: Optional[Sequence[int]] = None,
        prefill_only: bool,
    ) -> EvictionRequest:
        """Validate and reserve an append without mutating committed history."""
        if self.failed:
            raise ValueError("This recurrent session failed and must be closed.")
        if self._active is not None:
            raise ValueError(
                "An attention-eviction session already has an active request."
            )
        if positions is None or len(positions) != 3:
            raise ValueError("Attention-eviction requests require three MRoPE axes.")
        if any(len(axis) != len(input_ids) for axis in positions):
            raise ValueError("MRoPE positions must cover every appended input token.")
        if any(
            type(value) is not int or value < 0 for axis in positions for value in axis
        ):
            raise ValueError("MRoPE positions must be nonnegative integers.")
        combined_ids = self.input_ids + tuple(input_ids)
        if len(combined_ids) <= self.committed_len:
            raise ValueError("A request must consume at least one new physical token.")

        keep_ids: frozenset[int] = frozenset()
        if keep_first_token_ids is not None:
            if evict_to is None:
                raise ValueError(
                    "evict_attention_keep_first_token_ids requires evict_attention_to."
                )
            if prefill_only:
                raise ValueError(
                    "evict_attention_keep_first_token_ids requires generation "
                    "(max_new_tokens > 0)."
                )
            if any(type(tok) is not int or tok < 0 for tok in keep_first_token_ids):
                raise ValueError(
                    "evict_attention_keep_first_token_ids must contain nonnegative integers."
                )
            keep_ids = frozenset(keep_first_token_ids)

        if evict_to is not None:
            if type(evict_to) is not int or not 0 <= evict_to <= len(combined_ids):
                raise ValueError(
                    "The retained attention length is outside this request."
                )

        combined_positions = (
            self.positions[0] + tuple(positions[0]),
            self.positions[1] + tuple(positions[1]),
            self.positions[2] + tuple(positions[2]),
        )
        request = EvictionRequest(
            input_ids=combined_ids,
            positions=combined_positions,
            previous_committed_len=self.committed_len,
            physical_start=self.physical_tokens,
            evict_to=evict_to,
            keep_first_token_ids=keep_ids,
            prefill_only=prefill_only,
        )
        self._active = request
        return request

    def finish(
        self,
        request: EvictionRequest,
        *,
        input_ids: Sequence[int],
        output_ids: Sequence[int],
        consumed_len: int,
    ) -> tuple[int, bool]:
        """Commit consumed tokens and return ``(retained_len, did_evict)``."""
        if self.failed or request is not self._active:
            raise ValueError("Cannot commit an inactive or failed recurrent request.")
        if len(input_ids) != len(request.input_ids):
            raise ValueError("Token padding changed the explicit MRoPE input length.")
        logical_ids = tuple(input_ids) + tuple(output_ids)
        if not len(input_ids) <= consumed_len <= len(logical_ids):
            raise ValueError("Consumed length must cover the prompt without overshoot.")
        if consumed_len < request.previous_committed_len:
            raise ValueError("A request cannot rewind the recurrent state.")
        if request.prefill_only and request.evict_to is not None:
            if consumed_len != len(logical_ids):
                raise ValueError(
                    "All tokens must be consumed before attention eviction."
                )

        keep_turn = request.evict_to is None or (
            not request.prefill_only
            and bool(output_ids)
            and int(output_ids[0]) in request.keep_first_token_ids
        )
        if keep_turn:
            retained_len = consumed_len
            logical_len = len(logical_ids)
            did_evict = False
        else:
            assert request.evict_to is not None
            retained_len = request.evict_to
            logical_len = retained_len
            did_evict = True

        self.input_ids = logical_ids[:logical_len]
        sliced = request.position_slice(0, logical_len)
        self.positions = (tuple(sliced[0]), tuple(sliced[1]), tuple(sliced[2]))
        self.physical_tokens += consumed_len - request.previous_committed_len
        self.committed_len = retained_len
        self._active = None
        return retained_len, did_evict

    def abort(self, request: EvictionRequest, *, consumed: bool = True) -> None:
        """Release an unconsumed reservation or invalidate consumed history."""
        if request is self._active:
            self.failed = consumed
            self._active = None
