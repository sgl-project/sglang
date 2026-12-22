"""Detokenizer dispatch counters and offline comparison of two /metrics scrapes."""

from __future__ import annotations

import math

_ROWS = "sglang:detokenizer_worker_dispatched_rows_total"
_TOKENS = "sglang:detokenizer_worker_dispatched_token_ids_total"


class DetokenizerWorkerLoad:
    """Bind one pair per worker at startup, including workers with no traffic."""

    def __init__(self, ipc_names: list[str], *, registry=None):
        # Import only once the multiprocess directory has been set up.
        from prometheus_client import REGISTRY, Counter

        if registry is None:
            registry = REGISTRY
        rows = Counter(
            _ROWS,
            "Token output rows dispatched to a detokenizer, including repeated stream emissions.",
            ["worker"],
            registry=registry,
        )
        tokens = Counter(
            _TOKENS,
            "New output token IDs dispatched to a detokenizer.",
            ["worker"],
            registry=registry,
        )
        self._by_target = {
            ipc: (rows.labels(str(i)), tokens.labels(str(i)))
            for i, ipc in enumerate(ipc_names)
        }

    def record(self, target: str, rows: int, token_ids: int) -> None:
        row_counter, token_counter = self._by_target[target]
        row_counter.inc(rows)
        if token_ids:
            token_counter.inc(token_ids)


def _counters(text: str, workers: int) -> dict[tuple[str, int], int]:
    from prometheus_client.parser import text_string_to_metric_families

    values = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name not in (_ROWS, _TOKENS):
                continue
            worker = sample.labels.get("worker", "")
            if set(sample.labels) != {"worker"} or not worker.isdecimal():
                raise ValueError("Expected an unaggregated single-router scrape")
            index = int(worker)
            key = sample.name, index
            if index >= workers or key in values:
                raise ValueError(f"Unexpected or duplicate worker {index}")
            value = sample.value
            if (
                not math.isfinite(value)
                or not 0 <= value < 2**53
                or value != int(value)
            ):
                raise ValueError(f"Invalid counter for worker {index}")
            values[key] = int(value)
    if len(values) != 2 * workers:
        raise ValueError(
            "Missing worker counters. Check --enable-metrics and worker count"
        )
    return values


def compare_worker_load(
    before: str,
    after: str,
    *,
    workers: int,
    threshold: float = 1.5,
    min_rows: int = 100,
) -> dict:
    """Compare dispatch shares within one router lifetime, retaining idle workers."""
    if workers < 2 or not 1 < threshold <= workers or min_rows < 1:
        raise ValueError(
            "Require workers >= 2, 1 < threshold <= workers and min_rows >= 1"
        )
    start = _counters(before, workers)
    end = _counters(after, workers)
    delta = {key: value - start[key] for key, value in end.items()}
    if any(value < 0 for value in delta.values()):
        raise ValueError("Counter reset detected. Take two new scrapes after restart")
    if any(delta[_TOKENS, i] and not delta[_ROWS, i] for i in range(workers)):
        raise ValueError("Tokens without rows. Retry with a longer scrape window")

    def measure(name: str) -> dict:
        counts = [delta[name, i] for i in range(workers)]
        total = sum(counts)
        peak = max(counts)
        ratio = peak * workers / total if total else None
        if not total:
            status = "no_data"
        elif sum(delta[_ROWS, i] for i in range(workers)) < min_rows:
            status = "insufficient_rows"
        else:
            status = "skewed" if ratio >= threshold else "within_threshold"
        return dict(
            status=status,
            total=total,
            by_worker=counts,
            peak_workers=[i for i, c in enumerate(counts) if c == peak]
            if total
            else [],
            peak_to_mean=ratio,
        )

    return dict(
        workers=workers,
        threshold=threshold,
        min_rows=min_rows,
        rows=measure(_ROWS),
        token_ids=measure(_TOKENS),
    )


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--workers", type=int, required=True, help="Configured detokenizer worker count"
    )
    parser.add_argument(
        "--threshold", type=float, default=1.5, help="Peak / mean ratio for skew"
    )
    parser.add_argument(
        "--min-rows", type=int, default=100, help="Minimum total rows for a verdict"
    )
    args = parser.parse_args()
    try:
        result = compare_worker_load(
            args.before.read_text(encoding="utf-8"),
            args.after.read_text(encoding="utf-8"),
            workers=args.workers,
            threshold=args.threshold,
            min_rows=args.min_rows,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
