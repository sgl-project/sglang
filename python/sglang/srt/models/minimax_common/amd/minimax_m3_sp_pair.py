# SPDX-License-Identifier: Apache-2.0
"""TP4 MiniMax prefill partition and 2-lane staggered SDMA rendezvous."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

MIN_SP = 4096
MIN_PAIR = 16384
MIN_LANE = 2048
MAX_BATCH = 32768
ALIGN = 4 * 32  # four ranks and whole 32-row UE8M0 scale groups


def sp_lane_mode() -> int:
    return 2


def partitions(tokens: int, paired: bool) -> tuple[slice, ...]:
    """Return contiguous, nonempty subbatches. Only the trailing one may pad."""
    if not MIN_SP <= tokens <= MAX_BATCH:
        return ()
    if not paired or tokens < MIN_PAIR:
        return (slice(0, tokens),)
    cut = ((tokens // 2 + ALIGN - 1) // ALIGN) * ALIGN
    if cut >= MIN_LANE and (tokens - cut) >= MIN_LANE:
        return (slice(0, cut), slice(cut, tokens))
    return (slice(0, tokens),)


class Pair:
    """N-lane (2/3/4) staggered SDMA rendezvous on one CUDA stream."""

    def __init__(self, max_lanes: int = 4):
        self._pool = ThreadPoolExecutor(
            max_workers=max(2, max_lanes), thread_name_prefix="m31-sdma"
        )

    def run(self, fn, n_lanes: int = 2, shift: int = 0):
        go = [Event() for _ in range(n_lanes)]
        yielded = [Event() for _ in range(n_lanes)]
        done = [False] * n_lanes
        pushes = [0] * n_lanes
        results = [None] * n_lanes
        errors = []

        def worker(i):
            def switch():
                pushes[i] += 1
                yielded[i].set()
                if not go[i].wait(timeout=120):
                    raise TimeoutError(f"SDMA lane {i} did not resume")
                go[i].clear()
                if errors:
                    raise RuntimeError("SDMA partner failed") from errors[0]

            try:
                if not go[i].wait(timeout=120):
                    raise TimeoutError(f"SDMA lane {i} did not start")
                go[i].clear()
                if errors:
                    raise RuntimeError("SDMA partner failed") from errors[0]
                results[i] = fn(i, switch)
            except BaseException as exc:
                errors.append(exc)
            finally:
                done[i] = True
                yielded[i].set()

        futs = [self._pool.submit(copy_context().run, worker, i) for i in range(n_lanes)]
        t = 0
        while not all(done) and not errors:
            for i in range(n_lanes):
                step = t - i * shift
                if step < 0 or done[i]:
                    continue
                yielded[i].clear()
                go[i].set()
                if not yielded[i].wait(timeout=120):
                    errors.append(TimeoutError(f"SDMA lane {i} timed out at step {step}"))
                    break
                if errors:
                    break
            t += 1
        for i in range(n_lanes):
            go[i].set()
        for f in futs:
            f.result()
        if errors:
            raise errors[0]
        if len(set(pushes)) != 1:
            raise RuntimeError(f"SDMA lanes have different phase counts: {pushes}")
        return tuple(results)
