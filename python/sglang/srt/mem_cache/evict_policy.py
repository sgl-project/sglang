from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional, Tuple, Union

if TYPE_CHECKING:
    from sglang.srt.mem_cache.radix_cache import TreeNode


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


class FlashGDSFStrategy(StateCostStrategy):
    """Frequency-, fork-, and cost-aware eviction for hybrid models' recurrent
    state checkpoints across L1 (device) and L2 (host) tiers, coupled with
    orphan-KV unit reclamation.

    Extends ``StateCostStrategy`` (inspired by FlashStates:
      paper: https://www.alphaxiv.org/abs/2611.flashstate
      code: https://github.com/FutureMLS-Lab/FlashStates
      project page: https://flashstates.ai
    ) with Greedy-Dual-Size-Frequency (GDSF) value scoring:

        H(n) = L_tier + min(freq_cap, init_weight + hits(n) + fork_bonus * forked(n))
                        * (restore_cost(fallback(n), depth(n)) / page_cost) ** alpha

    where ``fallback(n)`` is the depth of the nearest shallower live checkpoint
    on the same tier (or 0 if none) and ``L_tier`` is the tier's monotonic
    eviction watermark. Orphan full-attention KV with no live checkpoint in its
    subtree is reclaimed ahead of live KV, and newly demoted L2 states receive a
    nursery protection window (``l2_nursery_frac``) excluding redundant
    single-child interior checkpoints.
    """

    def __init__(
        self,
        d: float = 1.862e-5,
        e: float = 3.33e-6,
        alpha: float = 1.0,
        alpha_l1: Optional[float] = None,
        alpha_l2: Optional[float] = None,
        init_weight: float = 0.25,
        fork_bonus: float = 1.0,
        freq_cap: float = 16.0,
        l1_nursery_frac: float = 0.0,
        l2_nursery_frac: float = 0.12,
    ):
        super().__init__(d=d, e=e)
        a_l1 = alpha if alpha_l1 is None else alpha_l1
        a_l2 = alpha if alpha_l2 is None else alpha_l2
        for name, val in (("alpha", alpha), ("alpha_l1", a_l1), ("alpha_l2", a_l2)):
            if not math.isfinite(val) or val < 0:
                raise ValueError(
                    f"--radix-eviction-policy flash_gdsf requires finite, non-negative "
                    f"'{name}', got {val}."
                )
        if not math.isfinite(init_weight) or init_weight <= 0:
            raise ValueError(
                "--radix-eviction-policy flash_gdsf requires finite positive "
                f"'init_weight', got {init_weight}."
            )
        if not math.isfinite(fork_bonus) or fork_bonus < 0:
            raise ValueError(
                "--radix-eviction-policy flash_gdsf requires finite, non-negative "
                f"'fork_bonus', got {fork_bonus}."
            )
        if not math.isfinite(freq_cap) or freq_cap < init_weight:
            raise ValueError(
                "--radix-eviction-policy flash_gdsf requires finite 'freq_cap' >= "
                f"'init_weight', got freq_cap={freq_cap}, init_weight={init_weight}."
            )
        for name, val in (
            ("l1_nursery_frac", l1_nursery_frac),
            ("l2_nursery_frac", l2_nursery_frac),
        ):
            if not math.isfinite(val) or not (0.0 <= val < 1.0):
                raise ValueError(
                    f"--radix-eviction-policy flash_gdsf requires '{name}' in [0, 1), "
                    f"got {val}."
                )
        self.alpha = alpha
        self.alpha_l1 = a_l1
        self.alpha_l2 = a_l2
        self.init_weight = init_weight
        self.fork_bonus = fork_bonus
        self.freq_cap = freq_cap
        self.l1_nursery_frac = l1_nursery_frac
        self.l2_nursery_frac = l2_nursery_frac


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
