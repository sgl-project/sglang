"""Trial results for a proposed edit and its measured execution."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .transactions import LiveUpdateReply


class Reporter(Protocol):
    """Keep the predicted action separate from measured execution coverage."""

    def report_plan(self, reply: LiveUpdateReply) -> None:
        """Record the preview outcome, including failures without a plan."""
        ...

    def report_coverage(
        self,
        *,
        revision: str,
        target: str,
        expected_ranks: Sequence[int],
        observed_ranks: Sequence[int] | None,
    ) -> None:
        """Compare workload hits with the expected ranks for this revision and target.

        None means unmeasured. An empty sequence means zero hits. A graph
        capture alone cannot establish that the workload replayed the graph.
        """
        ...
