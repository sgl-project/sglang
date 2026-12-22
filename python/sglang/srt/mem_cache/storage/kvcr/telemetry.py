# SPDX-License-Identifier: Apache-2.0
"""Optional KVCR transfer telemetry, logged as one JSON line per interval."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

logger = logging.getLogger(__name__)

# Minimum time between two telemetry lines of one rank.
LOG_INTERVAL_SECONDS = 5.0


class IntervalStats:
    """KVCR TelemetryStats for one interval: counters, gauges, histogram summaries."""

    def __init__(self):
        self.counters = Counter()
        self.gauges = {}
        self.histograms = {}

    def increase_counter(self, name, value, labelvalues=()):
        self.counters[name, labelvalues] += value

    def set_gauge(self, name, value, labelvalues=()):
        self.gauges[name, labelvalues] = value

    def observe_histogram(self, name, value, labelvalues=()):
        key = name, labelvalues
        count, total, maximum = self.histograms.get(key, (0, 0, value))
        self.histograms[key] = count + 1, total + value, max(maximum, value)

    def is_empty(self):
        return not (self.counters or self.gauges or self.histograms)

    def reduce(self):
        values = {
            f"{name}[{','.join(labels)}].{kind}": value
            for kind, metrics in (("counter", self.counters), ("gauge", self.gauges))
            for (name, labels), value in metrics.items()
        }
        for (name, labels), summary in self.histograms.items():
            for kind, value in zip(("count", "sum", "max"), summary):
                values[f"{name}[{','.join(labels)}].{kind}"] = value
        return values


class TelemetryLog:
    """Logs a KVCR runner's interval stats at most every LOG_INTERVAL_SECONDS.

    get_stats() returns the interval since its previous call and starts a new
    one, so this must be its only caller. The caller serializes KVCR calls.
    """

    def __init__(self, rank: int):
        self._rank = rank
        self._enabled = True
        self._last = time.monotonic()

    def maybe_log(self, runner, *, force: bool = False) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        elapsed = now - self._last
        if not force and elapsed < LOG_INTERVAL_SECONDS:
            return
        self._last = now
        try:
            stats = runner.get_stats()
            if stats is not None and not stats.is_empty():
                logger.info(
                    "KVCR telemetry rank=%d interval_s=%.6f stats=%s",
                    self._rank,
                    elapsed,
                    json.dumps(stats.reduce(), sort_keys=True),
                )
        except Exception:
            # Optional diagnostics must not stop transfers or shutdown.
            self._enabled = False
            logger.warning(
                "KVCR telemetry logging disabled after failure", exc_info=True
            )
