"""Paired comparison of LIBERO runs from eval_libero.py.

Episodes are paired by (seed, task, episode), so both sides must use the same suite, tasks, episodes and noise
seeds, listed in the same order. Prints both success rates, per-task counts, discordant episodes, an exact
McNemar test, and a bootstrap 95 % CI of the success difference (resampling episodes within each seed and task).

With two or more baseline seeds it also applies the gate: the candidate passes if the CI lower bound is at least
-2 x the baseline's standard deviation across seeds. One seed per side is too noisy to pass it: on LIBERO-10,
main against itself moved by up to 1.8 pp between seeds.

  python compare.py --base results/main_s0 results/main_s1 results/main_s2 \\
                    --cand results/fp8_s0 results/fp8_s1 results/fp8_s2
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np


def load(run_dir: str) -> dict:
    out = {}
    for f in sorted(pathlib.Path(run_dir).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["task"], r["episode"])] = r
    if not out:
        raise SystemExit(f"no results in {run_dir}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--base", nargs="+", required=True, help="baseline run dirs, one per noise seed"
    )
    ap.add_argument(
        "--cand",
        nargs="+",
        required=True,
        help="candidate run dirs, same seeds and order",
    )
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    if len(args.base) != len(args.cand):
        raise SystemExit("--base and --cand need the same number of seeds")

    rows, errors, base_rates = [], 0, []
    for i, (bd, cd) in enumerate(zip(args.base, args.cand)):
        b, c = load(bd), load(cd)
        if set(b) != set(c):
            print(
                f"warning: {bd} vs {cd}: {len(set(b) ^ set(c))} unmatched episodes are skipped"
            )
        for k in sorted(set(b) & set(c)):
            errors += bool(b[k]["error"]) + bool(c[k]["error"])
            rows.append((i, k[0], k[1], bool(b[k]["success"]), bool(c[k]["success"])))
        base_rates.append(np.mean([r["success"] for r in b.values()]))
    a = np.array(rows, dtype=np.int64)
    n = len(a)
    print(f"{n} paired episodes over {len(args.base)} seed(s), {errors} errors")
    print(
        f"base {a[:, 3].sum()}/{n} = {100 * a[:, 3].mean():.1f} %   cand {a[:, 4].sum()}/{n} = {100 * a[:, 4].mean():.1f} %"
    )
    for t in sorted(set(a[:, 1])):
        m = a[:, 1] == t
        print(f"  task {t}: base {a[m, 3].sum()} / cand {a[m, 4].sum()} of {m.sum()}")

    b_only = int(((a[:, 3] == 1) & (a[:, 4] == 0)).sum())
    c_only = int(((a[:, 3] == 0) & (a[:, 4] == 1)).sum())
    k, m = min(b_only, c_only), b_only + c_only
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(k + 1)) / 2**m) if m else 1.0
    print(
        f"discordant: {b_only} base-only, {c_only} cand-only; exact McNemar p = {p:.3f}"
    )

    d = a[:, 4] - a[:, 3]
    strata = [
        np.where((a[:, 0] == s) & (a[:, 1] == t))[0]
        for s in sorted(set(a[:, 0]))
        for t in sorted(set(a[:, 1]))
    ]
    strata = [s for s in strata if len(s)]
    rng = np.random.default_rng(0)
    boots = np.array(
        [
            d[np.concatenate([rng.choice(s, len(s)) for s in strata])].mean()
            for _ in range(args.n_boot)
        ]
    )
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(
        f"difference {100 * d.mean():+.2f} pp, 95 % CI [{100 * lo:+.2f}, {100 * hi:+.2f}]"
    )

    if len(base_rates) >= 2:
        sd = float(np.std(base_rates, ddof=1))
        thr = -2 * sd
        verdict = "PASS" if lo >= thr else "FAIL"
        print(
            f"gate: baseline seed SD {100 * sd:.2f} pp -> lower bound must be >= {100 * thr:+.2f} pp: {verdict}"
        )
    else:
        print("gate: needs >= 2 baseline seeds")


if __name__ == "__main__":
    main()
