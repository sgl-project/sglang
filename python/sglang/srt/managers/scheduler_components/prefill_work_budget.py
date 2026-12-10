# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Decode-aware per-pass prefill work budget.

Static ``--chunked-prefill-size C`` bounds the number of new tokens in a prefill
pass, not the attention or sparse-indexer work required to compute them. At
shallow prefixes (e.g. 0-32K), a ``C``-token chunk completes quickly; at deep
contexts (256K-1M), the exact same ``C`` tokens attend over far more cached
history and can stall active decode streams for hundreds of milliseconds to
seconds.

When decode work is active, ``PrefillWorkBudget`` caps a prefill pass to a
single exact integer work budget ``C * D`` (where ``D`` is the configured depth
knee ``--decode-aware-prefill-depth-tokens``). Each admitted prefill shape with
logical depth ``L`` (``prefix_len``) and compute rows ``q``
(``extend_len + replay_len``) consumes::

    W(L, q) = q * max(D, L + q)

Properties:
- Shallow prefixes (``L + q <= D``): ``W(L, q) = q * D``, so the pass allows up
  to the full static ``C`` tokens with zero overhead on short/shallow prompts.
- Deep prefixes (``L + q > D``): ``q`` shrinks smoothly as context depth grows
  so deep chunks take bounded compute work rather than scaling linearly with
  context length.
- Idle decode (``running_batch`` empty or prefill-only): not constructed by the
  adder, preserving full static chunk throughput for cold long prompts.
- Exact integer arithmetic (``math.isqrt``): zero floating-point drift, zero
  wall-clock reads, and strictly identical decisions across TP/CP ranks.
"""

from __future__ import annotations

import math
from typing import Optional


class PrefillWorkBudget:
    """Tracks remaining depth-weighted prefill compute work within one pass."""

    def __init__(self, *, chunk_budget_tokens: int, depth_tokens: int) -> None:
        if chunk_budget_tokens <= 0:
            raise ValueError(
                f"chunk_budget_tokens must be positive, got {chunk_budget_tokens}"
            )
        if depth_tokens <= 0:
            raise ValueError(f"depth_tokens must be positive, got {depth_tokens}")
        self.chunk_budget_tokens = int(chunk_budget_tokens)
        self.depth_tokens = int(depth_tokens)
        self.total_work = self.chunk_budget_tokens * self.depth_tokens
        self.remaining_work = self.total_work
        self.admitted_count = 0

    @property
    def exhausted(self) -> bool:
        return self.remaining_work <= 0

    def work_cost(self, *, prefix_len: int, compute_tokens: int) -> int:
        """Exact integer work cost ``q * max(D, L + q)``."""
        depth = max(0, int(prefix_len))
        rows = max(0, int(compute_tokens))
        if rows == 0:
            return 0
        return rows * max(self.depth_tokens, depth + rows)

    def max_compute_tokens(
        self, prefix_len: int, work_limit: Optional[int] = None
    ) -> int:
        """Largest integer ``q >= 0`` with ``q * max(D, L + q) <= effective_work``.

        ``effective_work`` is ``remaining_work`` when ``work_limit`` is ``None``,
        or ``min(remaining_work, work_limit)`` when a caller further caps this
        candidate (e.g., to preserve planner-reserved room for shorter waiters).

        Proof of exactness:
        - Let ``q1 = R // D`` and ``q2 = (isqrt(L*L + 4*R) - L) // 2``.
        - If ``L + q1 <= D``, then ``q1 * (L + q1) <= q1 * D <= R``, so
          ``q2 >= q1`` and ``min(q1, q2) == q1`` is maximal.
        - If ``L + q1 > D``, then ``(D - L) <= q1 - 1 < R / D``, so
          ``(D - L) * D < R``, which forces ``q2 >= D - L`` (i.e. ``L + q2 >= D``),
          and ``q2 <= q1``, so ``min(q1, q2) == q2`` is maximal.
        """
        rem = (
            self.remaining_work
            if work_limit is None
            else min(self.remaining_work, work_limit)
        )
        if rem <= 0:
            return 0
        depth = max(0, int(prefix_len))
        q_shallow = rem // self.depth_tokens
        q_deep = (math.isqrt(depth * depth + 4 * rem) - depth) // 2
        return min(q_shallow, q_deep)

    def max_extend_tokens(
        self,
        *,
        prefix_len: int,
        replay_len: int,
        remaining: int,
        min_step: int,
        allow_progress_floor: bool,
        work_limit: Optional[int] = None,
    ) -> int:
        """Maximum extend tokens this candidate may take from the pass budget.

        ``replay_len`` is subtracted once from the compute-row cap so encoder
        SWA replay rows are billed alongside extend rows. When no request has
        been admitted yet in this pass (``allow_progress_floor=True``), at least
        one legal progress step (``min(remaining, min_step)``) is permitted so a
        very deep prompt can never livelock or produce an empty chunk; its
        commit then drains ``remaining_work`` to zero and closes the pass.
        """
        if remaining <= 0:
            return 0
        replay = max(0, int(replay_len))
        cap = max(
            0, self.max_compute_tokens(prefix_len, work_limit=work_limit) - replay
        )
        if allow_progress_floor:
            floor = min(int(remaining), max(1, int(min_step)))
            if cap < floor:
                cap = floor
        return min(int(remaining), cap)

    def consume(self, *, prefix_len: int, compute_tokens: int) -> None:
        """Debit a committed admission's logical work from the pass budget."""
        if compute_tokens <= 0:
            return
        self.admitted_count += 1
        cost = self.work_cost(prefix_len=prefix_len, compute_tokens=compute_tokens)
        self.remaining_work = max(0, self.remaining_work - cost)
