"""Decode retirement, driven step by step through `window_retire_to`, never
leaves a request more window rows past its cursor than
`WindowRetirement.kept_bound` prices."""

import itertools
import unittest

from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement, window_retire_to
from sglang.srt.utils.common import ceil_align
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=70, stage="weekly", runner_config="cpu")


def _most_rows_past_the_cursor(
    window,
    page,
    *,
    interval,
    checkpoint,
    ahead,
    shares,
    reprefill_tail,
    start,
    steps,
):
    """Decode from frontier ``start`` (the processed length less one) for
    ``steps`` steps, retiring as `ScheduleBatch.maybe_evict_swa` gates it and
    allocating ``ahead + 1`` rows past the frontier; the most rows past the
    cursor at any step."""

    def retire_to(cursor, frontier):
        # The latest checkpoint at or below the frontier, as
        # `UnifiedRadixCache.swa_retain_floor` keeps a window behind it.
        floor = frontier // checkpoint * checkpoint - window if checkpoint else None
        return window_retire_to(
            cursor,
            frontier,
            window=window,
            page_size=page,
            shares_prefixes=shares,
            reprefill_tail_tokens=reprefill_tail,
            retain_floor=floor,
        )

    # The prompt's last retirement left a page-aligned cursor.
    cursor = retire_to(0, start)
    most = 0
    for frontier in range(start, start + steps):
        if frontier - window >= cursor + interval:
            cursor = retire_to(cursor, frontier)
        allocated = ceil_align(frontier + ahead + 1, page)
        most = max(most, allocated - cursor)
    return most


class TestWindowRetirementBound(CustomTestCase):
    def test_decode_never_keeps_more_than_the_price(self):
        cases = 0
        over = []
        for (
            page,
            window,
            interval,
            checkpoint,
            ahead,
            shares,
            replay,
        ) in itertools.product(
            (1, 4, 16, 64),
            (3, 31, 32, 33, 127, 128, 500),
            (1, 3, 8, 128),
            (0, 8, 24, 64),
            (0, 1, 2),
            (True, False),
            (False, True),
        ):
            if checkpoint and not shares:
                # Without prefix sharing no checkpoint is matched or kept.
                continue
            if replay and not shares:
                continue
            reprefill_tail = window if replay else 0
            retirement = WindowRetirement(0, ahead, interval, shares)
            bound = retirement.kept_bound(
                window,
                page,
                ahead=ahead,
                checkpoint_interval=checkpoint,
                reprefill_tail_tokens=reprefill_tail,
            )
            span = window + max(interval, checkpoint) + reprefill_tail + 2 * page
            for start in range(window + page, window + page + span, 11):
                cases += 1
                most = _most_rows_past_the_cursor(
                    window,
                    page,
                    interval=interval,
                    checkpoint=checkpoint,
                    ahead=ahead,
                    shares=shares,
                    reprefill_tail=reprefill_tail,
                    start=start,
                    steps=2 * span,
                )
                if most > bound:
                    over.append(
                        (
                            page,
                            window,
                            interval,
                            checkpoint,
                            ahead,
                            shares,
                            replay,
                            start,
                            most,
                            bound,
                        )
                    )
        self.assertEqual(over, [])
        self.assertGreater(cases, 0)


if __name__ == "__main__":
    unittest.main()
