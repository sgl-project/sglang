# SPDX-License-Identifier: Apache-2.0
"""TP4 MiniMax prefill partition and N-lane (2/3/4) staggered SDMA rendezvous (V6)."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
from threading import Event

MIN_SP = 4096
MIN_PAIR = int(os.getenv("M31_V16_SP_MIN_PAIR", "16384"))
MIN_LANE = int(os.getenv("M31_V16_SP_MIN_LANE", "2048"))
MIN_TRI = int(os.getenv("M31_V16_SP_MIN_TRI", "24576"))
MAX_BATCH = 32768
QUAD_MAX_LANE = 8192   # 4 lanes x 8,192 = 32,768 (every lane <= 2,048 tokens/rank!)
TRI_MAX_LANE = 12288   # fallback if M31_V6_SP_QUAD=0 (3 lanes x 11,008)
ALIGN = 4 * 32  # four ranks and whole 32-row UE8M0 scale groups


def sp_lane_mode() -> int:
    if os.getenv("M31_V6_SP_QUAD", "0") != "0":
        return 4
    # V33: with replicated local shared expert (-55% COMPACT SDMA bytes), 2-lane 32K
    # (2 x 16,384) beats 3-lane by -31 ms (-9.6% vs V32) via 33% fewer MoE weight reads.
    default_lanes = "2" if os.getenv("M31_V33_SP_LOCAL_SHARED", "1") != "0" else "3"
    try:
        return 2 if int(os.getenv("M31_V5_SP_LANES", default_lanes)) <= 2 else 3
    except ValueError:
        return int(default_lanes)


def partitions(tokens: int, paired: bool) -> tuple[slice, ...]:
    """Return contiguous, nonempty subbatches. Only the trailing one may pad."""
    if not MIN_SP <= tokens <= MAX_BATCH:
        return ()
    if not paired or tokens < MIN_PAIR:
        return (slice(0, tokens),)
    mode = sp_lane_mode()
    if mode >= 4:
        # Keep every sub-lane <= 8,192 tokens (<= 2,048 tokens/rank -> hits single_tile & _nt GEMMs!)
        if tokens == 16384:
            return (slice(0, 8192), slice(8192, 16384))
        if tokens <= 24576:
            c1 = ((tokens // 3 + ALIGN - 1) // ALIGN) * ALIGN
            c2 = ((2 * tokens // 3 + ALIGN - 1) // ALIGN) * ALIGN
            if c1 >= MIN_SP and (c2 - c1) >= MIN_SP and (tokens - c2) >= MIN_SP and max(c1, c2 - c1, tokens - c2) <= QUAD_MAX_LANE:
                return (slice(0, c1), slice(c1, c2), slice(c2, tokens))
        # 24,577..32,768 -> 4 lanes <= 8,192 each (32,768 -> exact 4 x 8,192!)
        c1 = ((tokens // 4 + ALIGN - 1) // ALIGN) * ALIGN
        c2 = ((2 * tokens // 4 + ALIGN - 1) // ALIGN) * ALIGN
        c3 = ((3 * tokens // 4 + ALIGN - 1) // ALIGN) * ALIGN
        if (
            c1 >= MIN_SP and (c2 - c1) >= MIN_SP and (c3 - c2) >= MIN_SP and (tokens - c3) >= MIN_SP
            and max(c1, c2 - c1, c3 - c2, tokens - c3) <= QUAD_MAX_LANE
        ):
            return (slice(0, c1), slice(c1, c2), slice(c2, c3), slice(c3, tokens))
    if mode >= 3 and tokens >= MIN_TRI:
        c1 = ((tokens // 3 + ALIGN - 1) // ALIGN) * ALIGN
        c2 = ((2 * tokens // 3 + ALIGN - 1) // ALIGN) * ALIGN
        if (
            c1 >= MIN_SP
            and (c2 - c1) >= MIN_SP
            and (tokens - c2) >= MIN_SP
            and max(c1, c2 - c1, tokens - c2) <= TRI_MAX_LANE
        ):
            return (slice(0, c1), slice(c1, c2), slice(c2, tokens))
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
