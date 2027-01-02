# SPDX-License-Identifier: Apache-2.0
"""Standalone verification for the resume_boundaries O(N) rewrite.

Does not import the package (host_layout.py pulls torch/msgspec at import
time). Both the old and new implementations are inlined verbatim so this
script runs under any Python 3.9+ with no third-party deps.

Run:  py -3 scripts/verify_resume_boundaries.py
"""

from __future__ import annotations

import random
import timeit


# --- OLD implementation (current host_layout.py:147-160) --------------------
def resume_boundaries_old(page_exists: list[bool], *, trailing: int | None) -> list[int]:
    """A missing checkpoint creates holes, not a monotonically shrinking prefix."""
    if trailing is None:
        boundary = next(
            (i for i, hit in enumerate(page_exists) if not hit), len(page_exists)
        )
        return list(range(1, boundary + 1))
    if trailing < 1:
        raise ValueError("Trailing windows must contain at least one page")
    return [
        end
        for end in range(1, len(page_exists) + 1)
        if all(page_exists[max(0, end - trailing) : end])
    ]


# --- NEW implementation: O(N) sliding-window run counter ---------------------
def resume_boundaries_new(page_exists: list[bool], *, trailing: int | None) -> list[int]:
    """A missing checkpoint creates holes, not a monotonically shrinking prefix.

    The trailing branch counts a run of consecutive hits ending at each page.
    ``all(page_exists[end-trailing:end])`` is true exactly when that run is at
    least ``trailing`` long (clamped to the prefix start), so one pass replaces
    the per-end O(trailing) slice.
    """
    if trailing is None:
        boundary = next(
            (i for i, hit in enumerate(page_exists) if not hit), len(page_exists)
        )
        return list(range(1, boundary + 1))
    if trailing < 1:
        raise ValueError("Trailing windows must contain at least one page")

    boundaries: list[int] = []
    run = 0  # consecutive hits ending at the current page (1-indexed end)
    for end in range(1, len(page_exists) + 1):
        run = run + 1 if page_exists[end - 1] else 0
        # end is a valid resume point iff its trailing window is all hits.
        # The first (trailing-1) positions clamp to the prefix start: a run of
        # ``end`` hits there covers the whole [0, end) window.
        if run >= trailing or run >= end:
            boundaries.append(end)
    return boundaries


def equivalence_check(trials: int = 20000, max_n: int = 40, seed: int = 7) -> None:
    rng = random.Random(seed)
    mismatches = 0
    for t in range(trials):
        n = rng.randint(0, max_n)
        page_exists = [rng.random() < 0.6 for _ in range(n)]
        # trailing=None and trailing in [1, n+2]; also exercise trailing > n.
        for trailing in [None, *range(1, n + 3)]:
            try:
                old = resume_boundaries_old(page_exists, trailing=trailing)
            except Exception as e:
                # New must raise the same way for the same input.
                try:
                    resume_boundaries_new(page_exists, trailing=trailing)
                    print(f"MISMATCH (old raised, new did not): n={n} trailing={trailing} {e}")
                    mismatches += 1
                except Exception:
                    pass
                continue
            new = resume_boundaries_new(page_exists, trailing=trailing)
            if old != new:
                mismatches += 1
                print(f"MISMATCH n={n} trailing={trailing} page_exists={page_exists}")
                print(f"  old={old}")
                print(f"  new={new}")
                if mismatches >= 10:
                    return
    print(f"[equivalence] {trials} trials x several trailing values: "
          f"{'PASS' if mismatches == 0 else 'FAIL'} ({mismatches} mismatches)")


def edge_cases() -> None:
    # expected is computed from the OLD implementation, so this guards that the
    # rewrite reproduces the reference on hand-picked shapes.
    cases = [
        ([], None),
        ([], 1),
        ([True], None),
        ([True], 1),
        ([False], None),
        ([False], 1),
        ([True, False, True], None),               # existing test
        ([False, True, True, False], 2),            # existing test
        ([True, True, True, True], 2),
        ([True, True, False, True, True], 2),
        ([True] * 1000, 256),
        ([False] * 1000, 256),
        ([True, True, True], 10),                   # trailing > n
    ]
    ok = True
    for page_exists, trailing in cases:
        expected = resume_boundaries_old(page_exists, trailing=trailing)
        got = resume_boundaries_new(page_exists, trailing=trailing)
        if got != expected:
            ok = False
            print(f"[edge] FAIL n={len(page_exists)} trailing={trailing} "
                  f"got={got[:10]}... expected={expected[:10]}...")
    # trailing=0 raises the same ValueError.
    try:
        resume_boundaries_new([True], trailing=0)
        ok = False
        print("[edge] FAIL trailing=0 did not raise")
    except ValueError:
        pass
    print(f"[edge] {'PASS' if ok else 'FAIL'}")


def bench(label: str, fn, page_exists, trailing, number: int) -> float:
    t = timeit.timeit(lambda: fn(page_exists, trailing=trailing), number=number)
    return t / number


def perf_compare() -> None:
    print("\n[perf] old vs new, microseconds per call (best of number)")
    print(f"{'N':>7} {'trailing':>9} {'hit%':>5} {'old(us)':>10} {'new(us)':>10} {'speedup':>8}")
    rng = random.Random(123)
    number = 200
    for n, trailing, hitp in [
        (128, 128, 0.9),     # typical batch, trailing = full window
        (128, 16, 0.9),      # typical batch, small trailing
        (1024, 256, 0.9),    # long prefix, SWA-ish trailing
        (4096, 512, 0.9),    # very long prefix
        (8192, 1024, 0.9),   # stress: large N and trailing
        (8192, 8192, 0.9),   # trailing == N (worst case for old)
        (1024, 1024, 0.5),   # sparse hits, trailing == N
    ]:
        page_exists = [rng.random() < hitp for _ in range(n)]
        old_us = bench("old", resume_boundaries_old, page_exists, trailing, number) * 1e6
        new_us = bench("new", resume_boundaries_new, page_exists, trailing, number) * 1e6
        speedup = old_us / new_us if new_us > 0 else float("inf")
        print(f"{n:>7} {trailing:>9} {hitp*100:>4.0f}% {old_us:>10.2f} {new_us:>10.2f} {speedup:>7.1f}x")


def correctness_theory() -> None:
    """Explain the equivalence, then assert the invariant on random data."""
    rng = random.Random(99)
    for _ in range(5000):
        n = rng.randint(1, 60)
        page_exists = [rng.random() < 0.5 for _ in range(n)]
        trailing = rng.randint(1, n + 5)
        # The old code accepts end iff all(page_exists[max(0,end-trailing):end]).
        # The clamped window length is w = min(end, trailing). For that to be
        # all-True, the run of consecutive hits ending at end must be >= w.
        # new accepts iff run >= trailing OR run >= end. Since w = min(end,
        # trailing), run >= w is exactly (run >= trailing) or (run >= end).
        for end in range(1, n + 1):
            w = min(end, trailing)
            old_ok = all(page_exists[max(0, end - trailing):end])
            run = 0
            for k in range(end - 1, -1, -1):
                if page_exists[k]:
                    run += 1
                else:
                    break
            new_ok = run >= trailing or run >= end
            assert old_ok == new_ok, f"invariant broken n={n} end={end} trailing={trailing}"
    print("[theory] invariant old_ok == new_ok holds on 5000 random cases: PASS")


if __name__ == "__main__":
    correctness_theory()
    edge_cases()
    equivalence_check()
    perf_compare()
