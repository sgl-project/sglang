from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union

import msgspec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.radix_cache import TreeNode
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode

logger = logging.getLogger(__name__)
_FALLBACK_LOG_INTERVAL = 256


class EvictionPolicyViolation(RuntimeError):
    """Raised in strict invariant mode when a sandboxed eviction policy violates its contract."""


class EvictionNodeView(msgspec.Struct, frozen=True):
    """Read-only scalar projection of a radix tree node; hides mutable tree links and locks."""

    last_access_time: float
    creation_time: float
    hit_count: int
    priority: int
    key_len: int
    tlru_history_len: int = 0
    tlru_cached_prefix_len: int = 0

    @classmethod
    def from_node(cls, node: Union[TreeNode, UnifiedTreeNode]) -> EvictionNodeView:
        key_len = 0 if node.key is None else len(node.key)
        return cls(
            last_access_time=float(node.last_access_time),
            creation_time=float(node.creation_time),
            hit_count=int(node.hit_count),
            priority=int(node.priority),
            key_len=key_len,
            tlru_history_len=int(node._tlru_history_len),
            tlru_cached_prefix_len=int(node._tlru_cached_prefix_len),
        )


class EvictionStrategy(ABC):
    @abstractmethod
    def get_priority(self, node: TreeNode) -> Union[float, Tuple]:
        pass


class LRUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return node.last_access_time


class LFUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        return (node.hit_count, node.last_access_time)


class FIFOStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return node.creation_time


class MRUStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return -node.last_access_time


class FILOStrategy(EvictionStrategy):
    def get_priority(self, node: TreeNode) -> float:
        return -node.creation_time


class PriorityStrategy(EvictionStrategy):
    """Priority-aware eviction: lower priority values evicted first, then LRU within same priority."""

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # Return (priority, last_access_time) so lower priority nodes are evicted first
        return (node.priority, node.last_access_time)


class TLRUStrategy(EvictionStrategy):
    """Tail-Optimized LRU (Zhang et al., arXiv:2510.15152).

    A conversation with history length L whose next prompt is expected to add
    Q_hat tokens only has to keep L + Q_hat - threshold tokens cached to hold its
    next prefill under the TTFT budget; tokens past that budget cannot improve
    tail latency and are "TEL-safe", i.e. free to evict. Such nodes are reported
    as infinitely old, which is the implementation the paper suggests: the
    existing eviction driver then drains them before anything else (the paper's
    phase 1) and continues in plain recency order once they run out (phase 2),
    so neither eviction loop needs to know about T-LRU.

    threshold and next_prompt_estimate are token counts, whereas the paper states
    both in blocks; multiply the paper's values by page_size to convert.
    """

    def __init__(self, threshold: int = 0, next_prompt_estimate: int = 0):
        self.threshold = threshold
        self.next_prompt_estimate = next_prompt_estimate

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # node._tlru_history_len is the branch's high-water depth, i.e. the
        # paper's L, and deliberately does not shrink when the tail is trimmed.
        # Deriving L from what is still resident instead would leave the
        # shortened conversation over budget on the next pass too, and T-LRU
        # would walk it down to nothing rather than stopping after
        # (threshold - Q_hat) tokens.
        budget = max(
            node._tlru_history_len + self.next_prompt_estimate - self.threshold, 0
        )
        cached_without_this_node = node._tlru_cached_prefix_len - len(node.key)
        tel_safe = cached_without_this_node >= budget
        return (-1 if tel_safe else 0, node.last_access_time)


class StateCostStrategy(EvictionStrategy):
    """State-only, cost-based eviction of recurrent-state checkpoints, inspired by
    FlashStates:
      paper: https://www.alphaxiv.org/abs/2611.flashstate
      code: https://github.com/FutureMLS-Lab/FlashStates
      project page: https://flashstates.ai

    A checkpoint's priority is its stamp, the eviction watermark at its last use,
    plus the prefill it costs to rebuild from the nearest shallower checkpoint.
    Full KV is not ranked here: it stays in recency order, which is why
    get_priority matches LRUStrategy.
    """

    # Defaults are the GLM-5.3-Flash prefill-time fit published by FlashStates, in
    # seconds; only the ratio d/e affects the order, and other models may want
    # their own.
    #   paper: https://www.alphaxiv.org/abs/2611.flashstate
    #   code: https://github.com/FutureMLS-Lab/FlashStates
    #   project page: https://flashstates.ai
    def __init__(self, d: float = 1.862e-5, e: float = 3.33e-6):
        if not (math.isfinite(d) and math.isfinite(e)) or min(d, e) < 0 or d == e == 0:
            raise ValueError(
                "--radix-eviction-policy state_cost requires finite, non-negative "
                f"'d' and 'e' with at least one positive, got d={d}, e={e}."
            )
        self.d = d
        self.e = e

    def get_priority(self, node: TreeNode) -> float:
        return node.last_access_time

    def restore_cost(self, start: int, end: int) -> float:
        """Seconds of full-model prefill over tokens [start, end)."""
        return self.d * (end - start) + self.e * (end**2 - start**2) / 2e5


class SLRUStrategy(EvictionStrategy):
    def __init__(self, protected_threshold: int = 2):
        self.protected_threshold = protected_threshold

    def get_priority(self, node: TreeNode) -> Tuple[int, float]:
        # Priority Logic:
        # Smaller value = Evicted earlier.
        #
        # Segment 0 (Probationary): hit_count < threshold
        # Segment 1 (Protected): hit_count >= threshold
        #
        # Tuple comparison: (segment, last_access_time)
        # Nodes in segment 0 will always be evicted before segment 1.
        # Inside the same segment, older nodes (smaller time) are evicted first.

        is_protected = 1 if node.hit_count >= self.protected_threshold else 0
        return (is_protected, node.last_access_time)


def _normalize_priority_elements(
    raw: Union[int, float, Tuple[Union[int, float], ...]],
) -> Tuple[float, ...]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise EvictionPolicyViolation(f"non-finite eviction priority: {raw!r}")
        return (val,)
    if isinstance(raw, tuple) and len(raw) > 0:
        out = []
        for item in raw:
            if not isinstance(item, (int, float)) or isinstance(item, bool):
                raise EvictionPolicyViolation(
                    f"non-numeric tuple element in eviction priority: {item!r}"
                )
            val = float(item)
            if not math.isfinite(val):
                raise EvictionPolicyViolation(
                    f"non-finite tuple element in eviction priority: {item!r}"
                )
            out.append(val)
        return tuple(out)
    raise EvictionPolicyViolation(
        f"eviction priority must be a finite number or non-empty numeric tuple, got {raw!r}"
    )


class SandboxedEvictionStrategy(EvictionStrategy):
    """Executes an untrusted eviction scorer over read-only views with total-order validation."""

    def __init__(
        self,
        score_fn: Callable[
            [EvictionNodeView], Union[int, float, Tuple[Union[int, float], ...]]
        ],
        *,
        strict: Optional[bool] = None,
    ):
        self._score_fn = score_fn
        self._strict = strict
        self._arity: Optional[int] = None
        self.fallback_count: int = 0

    def _is_strict(self) -> bool:
        if self._strict is not None:
            return self._strict
        from sglang.srt.environ import InvariantCheckLevel
        from sglang.srt.utils.invariants import resolve_level

        return resolve_level() >= InvariantCheckLevel.STRICT

    def _handle_violation(
        self, node: Union[TreeNode, UnifiedTreeNode], exc: Exception
    ) -> Tuple[float, ...]:
        if self._is_strict():
            if isinstance(exc, EvictionPolicyViolation):
                raise exc
            raise EvictionPolicyViolation(
                f"sandboxed eviction scorer failed: {exc!r}"
            ) from exc
        if self.fallback_count % _FALLBACK_LOG_INTERVAL == 0:
            logger.warning(
                "SandboxedEvictionStrategy falling back to LRU after violation: %s",
                exc,
            )
        self.fallback_count += 1
        if self._arity is None:
            self._arity = 1
        # Prefix 1 sorts fallback keys homogeneously after valid prefix-0 keys of matching arity.
        recency = float(node.last_access_time)
        if not math.isfinite(recency):
            recency = 0.0
        return (1.0, recency) + (0.0,) * (self._arity - 1)

    def get_priority(self, node: Union[TreeNode, UnifiedTreeNode]) -> Tuple[float, ...]:
        try:
            view = EvictionNodeView.from_node(node)
            elems = _normalize_priority_elements(self._score_fn(view))
            if self._arity is None:
                self._arity = len(elems)
            elif len(elems) != self._arity:
                raise EvictionPolicyViolation(
                    f"inconsistent priority tuple arity: expected {self._arity}, got {len(elems)}"
                )
            return (0.0, *elems)
        except Exception as exc:
            return self._handle_violation(node, exc)
