"""Read-only policy sandboxes and permutation validators for scheduler decisions."""

from __future__ import annotations

import contextlib
import logging
import math
from typing import (
    TYPE_CHECKING,
    Callable,
    Collection,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import msgspec

from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.utils.invariants import resolve_level

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)
_FALLBACK_LOG_INTERVAL = 256

NumericKey = Union[int, float, Tuple[Union[int, float], ...]]


class PolicyContractViolation(RuntimeError):
    """Raised when a candidate scheduling or retraction policy violates safety contracts."""


class WaitingReqView(msgspec.Struct, frozen=True):
    """Immutable snapshot of a waiting request; omits wall-clock timestamps and live handles."""

    rid: str
    input_len: int
    output_len: int
    matched_prefix_tokens: int
    staged_storage_tokens: int
    max_new_tokens: int
    priority: int
    arrival_processed_tokens: int
    queue_position: int
    routing_key: str
    is_deprioritized: bool

    @property
    def uncached_prefill_tokens(self) -> int:
        cached = max(self.matched_prefix_tokens, self.staged_storage_tokens)
        return max(0, self.input_len + self.output_len - cached)


class DecodeRetractReqView(msgspec.Struct, frozen=True):
    """Immutable snapshot of an active decode request for retraction ranking."""

    index: int
    rid: str
    input_len: int
    output_len: int
    max_new_tokens: int
    priority: Optional[int]
    matched_prefix_tokens: int
    private_kv_tokens: int
    is_retractable: bool


def _normalize_numeric_key(
    raw: NumericKey, expected_arity: Optional[int]
) -> Tuple[float, ...]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise PolicyContractViolation(f"non-finite rank key: {raw!r}")
        elems = (val,)
    elif isinstance(raw, tuple) and len(raw) > 0:
        parsed: List[float] = []
        for item in raw:
            if not isinstance(item, (int, float)) or isinstance(item, bool):
                raise PolicyContractViolation(
                    f"non-numeric rank tuple element: {item!r}"
                )
            val = float(item)
            if not math.isfinite(val):
                raise PolicyContractViolation(
                    f"non-finite rank tuple element: {item!r}"
                )
            parsed.append(val)
        elems = tuple(parsed)
    else:
        raise PolicyContractViolation(
            f"rank key must be a finite number or non-empty numeric tuple, got {raw!r}"
        )
    if expected_arity is not None and len(elems) != expected_arity:
        raise PolicyContractViolation(
            f"inconsistent rank tuple arity: expected {expected_arity}, got {len(elems)}"
        )
    return elems


def _should_raise(strict: Optional[bool]) -> bool:
    if strict is not None:
        return strict
    return resolve_level() >= InvariantCheckLevel.STRICT


def build_waiting_views(
    waiting_queue: Sequence[Req],
    *,
    deprioritized_rids: Collection[str] = (),
    staged_tokens_fn: Optional[Callable[[Req], int]] = None,
) -> Tuple[WaitingReqView, ...]:
    views: List[WaitingReqView] = []
    seen_rids = set()
    for pos, req in enumerate(waiting_queue):
        rid = str(req.rid)
        if rid in seen_rids:
            raise PolicyContractViolation(f"duplicate rid in waiting_queue: {rid!r}")
        seen_rids.add(rid)
        sp = req.sampling_params
        max_new = (
            0 if sp is None or sp.max_new_tokens is None else int(sp.max_new_tokens)
        )
        staged = int(staged_tokens_fn(req)) if staged_tokens_fn is not None else 0
        raw_prio = req.priority
        views.append(
            WaitingReqView(
                rid=rid,
                input_len=len(req.origin_input_ids),
                output_len=len(req.output_ids),
                matched_prefix_tokens=int(req.num_matched_prefix_tokens),
                staged_storage_tokens=staged,
                max_new_tokens=max_new,
                priority=0 if raw_prio is None else int(raw_prio),
                arrival_processed_tokens=int(req.arrival_processed_tokens),
                queue_position=pos,
                routing_key=str(req.routing_key or ""),
                is_deprioritized=rid in deprioritized_rids,
            )
        )
    return tuple(views)


def validate_waiting_permutation(
    expected_rids: Sequence[str], proposed_rids: Sequence[str]
) -> List[str]:
    proposed = list(proposed_rids)
    if len(proposed) != len(expected_rids):
        raise PolicyContractViolation(
            f"waiting permutation length mismatch: expected {len(expected_rids)}, got {len(proposed)}"
        )
    if set(proposed) != set(expected_rids):
        raise PolicyContractViolation(
            "waiting permutation must contain the exact same rids without duplicates"
        )
    return proposed


def make_key_waiting_ranker(
    key_fn: Callable[[WaitingReqView, int], NumericKey],
) -> Callable[[Tuple[WaitingReqView, ...], int], List[str]]:
    def _ranker(views: Tuple[WaitingReqView, ...], processed_tokens: int) -> List[str]:
        arity: Optional[int] = None
        keyed: List[Tuple[Tuple[float, ...], int, str]] = []
        for view in views:
            norm = _normalize_numeric_key(key_fn(view, processed_tokens), arity)
            arity = len(norm)
            # Tie-break on deterministic queue_position so TP ranks never diverge.
            keyed.append((norm, view.queue_position, view.rid))
        keyed.sort()
        return [rid for _, _, rid in keyed]

    return _ranker


class WaitingQueueSandbox:
    """Validates candidate waiting-queue proposals and falls back to FCFS on failure."""

    def __init__(
        self,
        propose_fn: Callable[[Tuple[WaitingReqView, ...], int], Sequence[str]],
        *,
        strict: Optional[bool] = None,
    ):
        self._propose_fn = propose_fn
        self._strict = strict
        self.fallback_count: int = 0

    def rank(
        self,
        waiting_queue: Sequence[Req],
        *,
        processed_tokens: int = 0,
        deprioritized_rids: Collection[str] = (),
        staged_tokens_fn: Optional[Callable[[Req], int]] = None,
    ) -> List[Req]:
        reqs = list(waiting_queue)
        if len(reqs) <= 1:
            return reqs
        try:
            views = build_waiting_views(
                reqs,
                deprioritized_rids=deprioritized_rids,
                staged_tokens_fn=staged_tokens_fn,
            )
            by_rid = {str(r.rid): r for r in reqs}
            ordered_rids = validate_waiting_permutation(
                [v.rid for v in views],
                self._propose_fn(views, int(processed_tokens)),
            )
            return [by_rid[rid] for rid in ordered_rids]
        except Exception as exc:
            if _should_raise(self._strict):
                if isinstance(exc, PolicyContractViolation):
                    raise
                raise PolicyContractViolation(
                    f"waiting-queue policy failed: {exc!r}"
                ) from exc
            if self.fallback_count % _FALLBACK_LOG_INTERVAL == 0:
                logger.warning(
                    "WaitingQueueSandbox falling back to FCFS after violation: %s",
                    exc,
                )
            self.fallback_count += 1
            return reqs


def build_decode_retract_views(reqs: Sequence[Req]) -> Tuple[DecodeRetractReqView, ...]:
    views: List[DecodeRetractReqView] = []
    for idx, req in enumerate(reqs):
        in_len = len(req.origin_input_ids)
        out_len = len(req.output_ids)
        matched = int(req.num_matched_prefix_tokens)
        # Tokens beyond the shared prefix represent immediate private reclaim potential.
        private_tokens = max(0, in_len + out_len - matched)
        sp = req.sampling_params
        max_new = (
            0 if sp is None or sp.max_new_tokens is None else int(sp.max_new_tokens)
        )
        raw_prio = req.priority
        views.append(
            DecodeRetractReqView(
                index=idx,
                rid=str(req.rid),
                input_len=in_len,
                output_len=out_len,
                max_new_tokens=max_new,
                priority=None if raw_prio is None else int(raw_prio),
                matched_prefix_tokens=matched,
                private_kv_tokens=private_tokens,
                is_retractable=req.beam_group is None,
            )
        )
    return tuple(views)


def validate_retraction_permutation(
    num_reqs: int, proposed_indices: Sequence[int]
) -> List[int]:
    indices = [int(i) for i in proposed_indices]
    if len(indices) != num_reqs or set(indices) != set(range(num_reqs)):
        raise PolicyContractViolation(
            f"retraction order must be a permutation of range({num_reqs}), got {indices!r}"
        )
    return indices


def default_length_retraction_order(reqs: Sequence[Req]) -> List[int]:
    indices = list(range(len(reqs)))
    indices.sort(
        key=lambda i: (len(reqs[i].output_ids), -len(reqs[i].origin_input_ids)),
        reverse=True,
    )
    return indices


def radix_reclaim_retraction_order(
    views: Tuple[DecodeRetractReqView, ...],
) -> List[int]:
    """Keep high-decode-progress or low-private-yield requests; retract private-KV hogs first."""
    scored: List[Tuple[float, int, int, int]] = []
    for v in views:
        # Sequential decode steps are costly to replay; divide by immediately reclaimable private KV.
        reclaim = max(1, v.private_kv_tokens)
        keep_ratio = (1 + v.output_len) / reclaim
        scored.append((keep_ratio, v.output_len, -v.private_kv_tokens, -v.index))
    order = list(range(len(views)))
    order.sort(key=lambda i: scored[i], reverse=True)
    return order


class DecodeRetractionSandbox:
    """Validates candidate decode retraction orderings and falls back to length order."""

    def __init__(
        self,
        propose_fn: Callable[[Tuple[DecodeRetractReqView, ...]], Sequence[int]],
        *,
        strict: Optional[bool] = None,
    ):
        self._propose_fn = propose_fn
        self._strict = strict
        self.fallback_count: int = 0

    def order(self, reqs: Sequence[Req]) -> List[int]:
        if len(reqs) <= 1:
            return list(range(len(reqs)))
        try:
            views = build_decode_retract_views(reqs)
            return validate_retraction_permutation(len(reqs), self._propose_fn(views))
        except Exception as exc:
            if _should_raise(self._strict):
                if isinstance(exc, PolicyContractViolation):
                    raise
                raise PolicyContractViolation(
                    f"decode retraction policy failed: {exc!r}"
                ) from exc
            if self.fallback_count % _FALLBACK_LOG_INTERVAL == 0:
                logger.warning(
                    "DecodeRetractionSandbox falling back to length order after violation: %s",
                    exc,
                )
            self.fallback_count += 1
            return default_length_retraction_order(reqs)


_active_retraction_sandbox: Optional[DecodeRetractionSandbox] = None


def get_active_retraction_sandbox() -> Optional[DecodeRetractionSandbox]:
    return _active_retraction_sandbox


@contextlib.contextmanager
def override_retraction_sandbox(
    sandbox: Optional[DecodeRetractionSandbox],
) -> Iterator[None]:
    global _active_retraction_sandbox
    prev = _active_retraction_sandbox
    _active_retraction_sandbox = sandbox
    try:
        yield
    finally:
        _active_retraction_sandbox = prev
