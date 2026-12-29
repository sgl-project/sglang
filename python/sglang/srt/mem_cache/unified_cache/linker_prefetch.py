"""Rank agreement and device capacity for external cache reads."""

import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from itertools import islice

import torch

logger = logging.getLogger(__name__)


def prefetch_budget(capacity: int) -> int:
    # Heuristic reserve for running batches, in tokens. Zero disables the cap.
    if capacity < 524_288:
        return 0
    return capacity - min(capacity // 4, 262_144)


def common_prefix_pages(
    candidates: Sequence[list[int]],
    page_counts: Sequence[int],
    reduce: Callable,
    *,
    probes: bool = True,
) -> list[int]:
    # A trailing window can leave holes. Intersect the full sets, not their maxima.
    lengths = [pages + 1 for pages in page_counts]
    mask = (torch.zeros if probes else torch.ones)(sum(lengths), dtype=torch.int)
    if probes:
        offset = 0
        indices = []
        for length, hits in zip(lengths, candidates, strict=True):
            indices.extend(offset + p for p in hits if 0 < p < length)
            offset += length
        if indices:
            mask[torch.tensor(indices, dtype=torch.long)] = 1
    reduce(mask, torch.distributed.ReduceOp.MIN)
    result = []
    for segment in mask.split(lengths):
        common = segment.nonzero()
        result.append(int(common[-1].item()) if common.numel() else 0)
    return result


def load_progress(future: Future[bool] | None, *, discard: bool) -> tuple[int, int]:
    if future is None:
        return 1, 0
    if not future.done():
        return 0, 0
    if future.cancelled():
        return 1, 0
    try:
        return 1, int(future.result() is True and not discard)
    except Exception:
        logger.warning("External linker prefetch failed", exc_info=True)
        return 1, 0


def sync_prefetch_progress(
    *,
    published: int | None,
    lookups: list[Future | None],
    loads: list[tuple[Future[bool] | None, bool]],
    waits: list[tuple[float | None, float]],
    reduce: Callable,
) -> tuple[int, list[int], list[tuple[int, int]], list[bool]]:
    # MIN combines lookup refusal (-1), pending (0) and readiness (1).
    packed = [] if published is None else [published]
    packed.extend(-1 if f is None else int(f.done()) for f in lookups)
    for future, discard in loads:
        packed.extend(load_progress(future, discard=discard))
    if waits:
        now = time.perf_counter()
        packed.extend(start is None or now - start <= limit for start, limit in waits)
    if packed:
        vote = torch.tensor(packed, dtype=torch.int)
        reduce(vote, torch.distributed.ReduceOp.MIN)
        packed = vote.tolist()
    values = iter(packed)
    done = next(values) if published is not None else 0
    ready = list(islice(values, len(lookups)))
    verdicts = [(next(values), next(values)) for _ in loads]
    return done, ready, verdicts, [not ok for ok in values]
