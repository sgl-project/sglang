"""`RunningWindowPricing` must equal `request_demand`'s window tokens for a
running request, over a wide grid of pool geometries and decode estimates."""

import itertools
import unittest

from sglang.srt.mem_cache.kv.alloc.demand import (
    DemandPurpose,
    decode_estimate_tokens,
    demand_inputs,
    running_window_pricing,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, stage="weekly", runner_config="cpu")


class TestRunningWindowPricing(CustomTestCase):
    def test_every_geometry_and_estimate(self):
        # fractional estimates come from an early-EOS ratio
        estimates = (0, 1, 2, 3, 15, 16, 17, 63, 64, 65, 129, 600, 4096, 0.5, 37.25)
        for (
            page,
            window,
            interval,
            checkpoint,
            ahead,
            shares,
            replay,
            by_forward,
        ) in itertools.product(
            (1, 4, 16, 64),
            (None, 0, 3, 31, 32, 33, 127, 128, 4096),
            (1, 3, 8, 128),
            (0, 8, 64),
            (0, 1, 2),
            (True, False),
            (False, True),
            (False, True),
        ):
            windows = (("w", window), ("full", None))
            reprefill_tail = window if replay and shares and window else 0
            pricing = running_window_pricing(
                windows,
                page_size=page,
                eviction_interval=interval,
                checkpoint_interval=checkpoint,
                decode_retire_lag=ahead,
                reprefill_tail_tokens=reprefill_tail,
                shares_prefixes=shares,
                retire_by_forward=by_forward,
            )
            for estimate, held in itertools.product(
                estimates, (0, 1, page, 2 * page + 1, 300)
            ):
                expected = demand_inputs(
                    DemandPurpose.RUNNING,
                    0,
                    estimate,
                    windows=dict(windows),
                    page_size=page,
                    chunk_limit=None,
                    prefill_retire_lag=0,
                    eviction_interval=interval,
                    checkpoint_interval=checkpoint,
                    decode_retire_lag=ahead,
                    reprefill_tail_tokens=reprefill_tail,
                    held_window_tokens={"w": held},
                    shares_prefixes=shares,
                    retire_by_forward=by_forward,
                ).demand()
                offsets = {"w": 0, "full": 0}
                pricing.add_window_tokens(
                    offsets, decode_estimate_tokens(estimate), {"w": held}
                )
                if offsets != dict(expected.window_tokens):
                    self.fail(
                        f"page {page} window {window} interval {interval} "
                        f"checkpoint {checkpoint} ahead {ahead} shares {shares} "
                        f"tail {reprefill_tail} estimate {estimate} held {held}: "
                        f"{offsets} != {dict(expected.window_tokens)}"
                    )


if __name__ == "__main__":
    unittest.main()
